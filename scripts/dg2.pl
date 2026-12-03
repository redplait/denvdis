#!perl -w
# SASS stall counts optimizator - see details at https://redplait.blogspot.com/2026/07/optimization-of-sass-stall-counts.html
use strict;
use warnings;
use Elf::Reader;
use Cubin::Ced;
use Cubin::Attrs;
use Getopt::Std;
use Carp;
use Data::Dumper;
use Time::HiRes qw(gettimeofday tv_interval);

# options
use vars qw/$opt_A $opt_a $opt_b $opt_C $opt_d $opt_e $opt_f $opt_g $opt_G $opt_i $opt_l $opt_m $opt_p $opt_P $opt_r $opt_R $opt_S $opt_s $opt_t $opt_T $opt_u $opt_U $opt_v $opt_w $opt_Y $opt_z/;

sub usage()
{
  print STDERR<<EOF;
Usage: $0 [options] file.cubin
 Options:
  -A - process annotations
  -a - try apply all instructions
  -b - track read/write barriers
  -C config.file
  -d - debug mode
  -e - try to eliminate false WaR/WaW
  -f section1,section2,... - filter for section names, like in nvd
  -G - generate initial config file and exit
  -g - build cf graph
  -i - profile
  -l - check latency and try to reduce stall counts
  -m - ignore instructions having min wait
  -P - do real patch. Don't forget to backup your CUBIN files
  -p - dump properties
  -r - dump relocs
  -R - try relaxed latency
  -s - try to find instructions to swap
  -S - dump instructions stat
  -t - track registers
  -T - track registers used in single block
  -u - try detect register reuse cache
  -U - analyze possible registers reuse
  -v - verbose mode
  -w - skip WaR pass
  -Y - collect yielding stat, output csv file name or '-'
  -z - don't patch usched_info, for debugging only
EOF
  exit(8);
}

### constants
use constant STAT_LIM => 15;
use constant MAX_REUSE_DIST => 0x70;
use constant MAX_SWAP_DIST => 0xa0;
# set to 0 to avoid swapping instructions having RELA
use constant DO_RELA => 1;
# set to 0 to skip Statistics::Basic methods
use constant YSTAT => 1;
# 2 for swapping pair, 2 instructions at left and 2 at right
use constant MIN_SWAP_WINDOW => 6;
use constant USCHED => 'usched_info';
use constant GAIN_LIMIT => 2;
use constant UR => 0x8000;

sub limit_stall
{
  my($diff, $stall) = @_;
  return 0 if ( $diff >= $stall );
  return GAIN_LIMIT if ( $diff > GAIN_LIMIT );
  $diff;
}

### globals
my($g_elf, $g_attrs, $g_ced, $g_syms, $g_w, $g_sm, $g_urz, $g_gattrs);
# annotations - for -A; stat - key is instuction name
my($g_sann, %g_ann_stat);
# ulb data (for EIATTR_UNUSED_LOAD_BYTE_OFFSET) - index of attribute & hash from get_ulb
my($g_ulb_idx, $g_ulb);
# if we need to patch attributes in nv_info with patch_sym_pair - we need keep index of .nv.info section and current symbol index
# g_start_sym - first symbol for this section (zeroing in sym_reset)
my($g_nv_idx, $g_currsym, $g_start_sym);
# stat for barriers, key is ins name, value is [ wait, read, write ] count
my %g_barstat;
### per code section globals
# syms inside section, curr_index and cached symbols
my(@gs_syms, $gs_cidx, $g_afsyms);
# relocs + indices of reloc(a) sections
my($gs_rel, $gs_rela, $gs_rel_idx, $gs_rela_idx);
# cb params
my(@gs_cbs, $gs_cb_size, $gs_cb_off);
# labels from attrs
my($gs_loffs, $gs_ibt, $gs_mbar);
# for -T
# some cyclomatic stat: count of blocks, back-edges, total instrs, total edges. filled in dg
# index 4 is public symbols count - filled in head_syms
my @g_cycls = ( 0, 0, 0, 0, 0 );
# used resources - reg, uniform regs, pred, uniform preds, score boards
# second set used for per-function stat
my @g_rsT = ( 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 );
# count of registers used in single block, regular at index 0, uniform at 1
my @g_sbrT = ( 0, 0 );
# stat for possibly reg pressure descrease - first two are (u)reg total, second two are (u)reg holes count
# next 4 items are: 4 - num of functions with holes,  5 - reduced regs, 6 - fully reduced funcs, 7 - partially reduced funcs
my @g_rpT = ( 0, 0, 0, 0, 0, 0, 0, 0 );
# for -u
my $gu_max = 0;
my($gu_off, %gu_cache);
# for -U - reuse stat
my $gU_found = 0; # total possible reuse count
my $gU_solved = 0; # actual reuse count
my $gU_dis_failed = 0; # times of disasm failures
my $gU_not_found = 0;  # cannot find reg or mask
my $gU_patched = 0;    # count of patched with -P
my $gU_bad_tabs = 0;   # count of patched with -P but having pending table
# reordering stat - total amount of instructions, swappable pairs count, total stall gain
my($gs_total, $gs_ords, $gs_gain, $gs_old_stall, $gs_too_narrow);
# reordering patch stat
my $gsp_skipped = 0;
my $gsp_patched = 0;
my $gsp_bad = 0;
my $gsp_bad_attrs = 0;
# instruction swap map
# key is instruction name (or pair)
# values is in -s pair [ selected, applied ], else [ total, patched ]
my %gi_stat;
# lmode stat
# indices: 0 - total instrs, 1 - total stalls, 2 - bad blocks, 3 - excess delay, 4 - amount of instrs in [3],
#  [5] - with range, [6] - breaked on CJ
# with -P [7] - count of patched, [8] - sum of decreased stalls
my @g_bl = ( 0, 0, 0, 0, 0, 0, 0, 0, 0 );
# stat for -R option, 0 - total relaxes, 1 - passed the filter, 2 - applied
my @g_R = ( 0, 0, 0 );
# stat for -e option, 0 - total adjacent instructions with orthogonal predicates, 1 - eliminated WaWs, 2 - eliminated WaRs
# 3 - total WaWs, 4 - total WaRs
my @ge_stat = ( 0, 0, 0, 0, 0 );
## -Y data - two hashes - for having req_bit_set/no yield and for yield/no req_bit_set
# key is instruction names, value - count
my(%g_ynoY, %g_ynoY_p, %g_ynoreq, %g_ynoreq_p, $g_ycsv);
# per-function yields stat - rolling and total. next 2 is yield without wait & 3 - wait without yield + 2 for their totals
my @g_ystat = ( 0, 0, 0, 0, 0, 0 );
# for max distance between two yields
# indices are
# 0 - total number of yield instructions
# 1 - total number of rolling distances
# 2 - current section name
# 3 - start of current block
# 4 - current distance
# 5 - curr stall sum
# 6 - total stalls
my @g_ydist = ( 0, 0, undef, 0, 0, 0, 0 );
# max distance, indices are
# 0 - value (number of instructions)
# 1 - section name
# 2 - offset
my @g_ymax_dist = ( 0, undef, 0 );
# and the same for stall sum
my @g_ymax_stall = ( 0, undef, 0 );
# and couple of arrays for distrance/stall sums to process with Statistics::Basic - when YSTAT is non-zero
my(@g_ydist_stat, @g_ystall_stat);
### config data
my $has_gcd = 0; # if we have config
# hash where key is section name and value is [ pairs of offset-end ]
# filled in read_config
my %gcd;
# war/waw ranges, key is section name, value [ array for war, array for waw ]
my %gc_ranges;
# war/waw ranges - assigned in filter_gcd
my($gc_war, $gc_waw);
# per-section filter, forms in filter_gcd, assigned in main sections loop
my $gcdf;
### profile data for -i options
# cumulative TV
my @gi_tvs;
# names
my @gi_names = (
 'attrs parsing',
 'dg',
 'disasm',
 'stall reducing',
 'swap'
);

sub dump_prof {
  return unless defined($opt_i);
  my $nlen = scalar(@gi_names);
  my $latch = 0;
  for my $i ( 0 .. $nlen - 1 ) {
    next unless defined($gi_tvs[$i]);
    printf("--- profile data\n") if ( !$latch++ );
    printf(" %s: %f\n", $gi_names[$i], $gi_tvs[$i]);
  }
}

# return sub to stop profiling
# arg - index into gi_tvs
sub prof {
  return undef unless(defined $opt_i);
  my $idx = shift;
  my $ts = [ gettimeofday() ];
  return sub {
    my $diff = tv_interval($ts, [gettimeofday()]);
    printf(";TS %s: %f\n", $gi_names[$idx], $diff) if ( defined $opt_v );
    if ( defined $gi_tvs[$idx] ) { $gi_tvs[$idx] += $diff; }
    else { $gi_tvs[$idx] = $diff; }
    $diff;
  };
}

sub in_lmode { defined($opt_l); }

sub reg_red_mode { defined($opt_t) && defined($opt_T) && !defined($opt_l); }

sub dump_cycls
{
  printf("%d total blocks %d total instrs", $g_cycls[0], $g_cycls[2]);
  printf(" avg block %f instrs", 1.0 * $g_cycls[2] / $g_cycls[0]) if $g_cycls[0];
  printf(", %d back-edges, total %d edges", $g_cycls[1], $g_cycls[3]);
  printf(" %f", 1.0 * $g_cycls[1] / $g_cycls[3]) if $g_cycls[3];
  printf("\n");
  printf("%d public syms, avg len %f blocks\n", $g_cycls[4], 1.0 * $g_cycls[0] / $g_cycls[4]) if $g_cycls[4];
  # dump srT
  if ( $g_cycls[0] ) {
    printf("; %d regs, avg %f per block\n", $g_rsT[0], 1.0 * $g_rsT[0] / $g_cycls[0] ) if $g_rsT[0];
    printf("; %d uregs, avg %f per block\n", $g_rsT[1], 1.0 * $g_rsT[1] / $g_cycls[0] ) if $g_rsT[1];
    printf("; %d preds, avg %f per block\n", $g_rsT[2], 1.0 * $g_rsT[2] / $g_cycls[0] ) if $g_rsT[2];
    printf("; %d upreds, avg %f per block\n", $g_rsT[3], 1.0 * $g_rsT[3] / $g_cycls[0] ) if $g_rsT[3];
    printf("; %d BD, avg %f per block\n", $g_rsT[4], 1.0 * $g_rsT[4] / $g_cycls[0] ) if $g_rsT[4];
  }
  # dump found holes in registers
  printf("; %d holes in regs (%d), %f\n", $g_rpT[2], $g_rpT[0], 1.0 * $g_rpT[2] / $g_rpT[0]) if ( $g_rpT[0] && $g_rpT[2] );
  printf("; %d holes in uregs (%d), %f\n", $g_rpT[3], $g_rpT[1], 1.0 * $g_rpT[3] / $g_rpT[1]) if ( $g_rpT[1] && $g_rpT[3] );
  if ( $g_rpT[4] ) {
    printf("; %d functions with holes (%f from total), can reduce %d holes", $g_rpT[4], 1.0 * $g_rpT[4] / $g_cycls[4], $g_rpT[5]);
    printf(" %f from %d", 1.0 * $g_rpT[5] / $g_rpT[2], $g_rpT[2]) if $g_rpT[2];
    printf("\n");
    printf("; %d fully reduced functions %f\n", $g_rpT[6], 1.0 * $g_rpT[6] / $g_rpT[4]) if $g_rpT[6];
    printf("; %d partially reduced functions %f\n", $g_rpT[7], 1.0 * $g_rpT[7] / $g_rpT[4]) if $g_rpT[7];
  }
  if ( defined $opt_Y ) {
    printf("; total %d yields, avg %f per function\n", $g_ystat[1], 1.0 * $g_ystat[1] / $g_cycls[4]) if $g_ystat[1];
    printf(";  total %d yields without waits, avg %f per function\n", $g_ystat[4], 1.0 * $g_ystat[4] / $g_cycls[4]) if $g_ystat[4];
    printf(";  total %d waits without yields, avg %f per function\n", $g_ystat[5], 1.0 * $g_ystat[5] / $g_cycls[4]) if $g_ystat[5];
  }
}

# arg: offset of new block
sub next_yblock {
  my $off = shift;
  $g_ydist[3] = $off;
  $g_ydist[4] = $g_ydist[5] = 0;
}

# open csv file and put fields names for -Y
sub open_ycsv {
  return unless(defined $opt_Y);
  return if ( $opt_Y eq '-' );
  open($g_ycsv, '>', $opt_Y) or die("cannot open csv file $opt_Y, error $!");
  # put fields
  # 0 - yield
  # 1 - instruction name
  # 2 - write dep barrier
  # 3 - read dep barrier
  # 4 - wait dep barrier
  # 5 - stall count
  # 6 - min wait
  # 7 - dual
  # 8 - latency from nv_lat!calc_latency
  printf($g_ycsv "yield,name,wdb,rdb,wait,stall,min_wait,dual,lat\n");
}

# process single instruction for -Y
# args: offset of instruction, is_yield, stall count
sub roll_y {
  my($off, $is_y, $stall) = @_;
  $g_ydist[4]++;
  $g_ydist[5] += $stall if defined($stall);
  return if ( $off == $g_ydist[3] ); # first instruction in block
  if ( $is_y ) {
printf("YYYY: %X %d %d %d\n", $off, $g_ydist[0], $g_ydist[1], $g_ydist[4]) if ( defined $opt_d );
    $g_ydist[0]++;
    $g_ydist[1] += $g_ydist[4];
    $g_ydist[6] += $g_ydist[5];
    if ( $g_ydist[4] > $g_ymax_dist[0] ) {
      $g_ymax_dist[0] = $g_ydist[4]; # value
      $g_ymax_dist[1] = $g_ydist[2]; # section name
      $g_ymax_dist[2] = $off; # offset
    }
    push @g_ydist_stat, $g_ydist[4] if ( $g_ydist[4] && YSTAT );
    if ( $g_ydist[5] && $g_ydist[5] > $g_ymax_stall[0] ) {
      $g_ymax_stall[0] = $g_ydist[5]; # value
      $g_ymax_stall[1] = $g_ydist[2]; # section name
      $g_ymax_stall[2] = $off; # offset
    }
    push @g_ystall_stat, $g_ydist[5] if ( $g_ydist[5] && YSTAT );
    $g_ydist[4] = $g_ydist[5] = 0;
  }
}

sub next_srT
{
  for my $i ( 0 .. 4 ) {
    $g_rsT[$i] += $g_rsT[$i + 5];
    $g_rsT[$i + 5] = 0;
  }
  $g_sbrT[0] = $g_sbrT[1] = 0;
  if ( defined $opt_Y ) {
    $g_ystat[1] += $g_ystat[0];
    $g_ystat[0] = 0;
    $g_ystat[4] += $g_ystat[2];
    $g_ystat[2] = 0;
    $g_ystat[5] += $g_ystat[3];
    $g_ystat[3] = 0;
  }
}

sub dump_estat
{
  return unless($ge_stat[0]);
  printf(">e %d adjacent instructions with orthogonal predicates\n", $ge_stat[0]);
  printf(">e %d eliminated WaWs %f\n", $ge_stat[1], 1.0 * $ge_stat[1] / $ge_stat[3]) if ( $ge_stat[1] && $ge_stat[3] );
  printf(">e %d eliminated WaRs %f\n", $ge_stat[2], 1.0 * $ge_stat[2] / $ge_stat[4]) if ( $ge_stat[2] && $ge_stat[4] );
}

sub dump_lmode_stat
{
  printf("%d blocks with bad latency\n", $g_bl[2]) if ( $g_bl[2] );
  printf("total %d instrs, %d with range, %d stalls\n", $g_bl[0], $g_bl[5], $g_bl[1]);
  printf("%d stalls gain: %f\n", $g_bl[3], 1.0 * $g_bl[3] / $g_bl[1]) if $g_bl[1];
  printf("%d instrs with gain: %f\n", $g_bl[4], 1.0 * $g_bl[4] / $g_bl[0]) if ( $g_bl[0] );
  printf("%d instrs break on CJ: %f\n", $g_bl[6], 1.0 * $g_bl[6] / $g_bl[4]) if ( $g_bl[6] && $g_bl[4]);
  printf("%d patched, %f\n", $g_bl[7], 1.0 * $g_bl[7] / $g_bl[4]) if ( $g_bl[7] && $g_bl[4]);
  printf("%d dec stalls, %f\n", $g_bl[8], 1.0 * $g_bl[8] / $g_bl[1]) if ( $g_bl[8] && $g_bl[1]);
  if ( defined $opt_R ) {
    printf("relaxed %d %f\n", $g_R[0], 1.0 * $g_R[0] / $g_bl[0]) if ( $g_bl[0] );
    printf("passed the filter %d %f\n", $g_R[1], 1.0 * $g_R[1] / $g_R[0]) if ( $g_R[0] && $g_R[1] );
    printf("applied relaxed %d %f (total %f)\n", $g_R[2], 1.0 * $g_R[2] / $g_R[1], 1.0 * $g_R[2] / $g_bl[0]) if ( $g_R[1] && $g_R[2] && $g_bl[0] );
  }
}

sub dump_swap_stat
{
  return unless($gs_ords);
  printf("Reordering stat: total %d swappable %d (%f)\n", $gs_total, $gs_ords, $gs_ords * 1.0 / $gs_total);
  printf(" skipped too narrow %d (%f)\n", $gs_too_narrow, $gs_too_narrow * 1.0 / $gs_total) if ( defined $gs_too_narrow );
  printf(" overall stalls %d, %f\n", $g_bl[1], $gs_gain * 1.0 / $g_bl[1]) if ( $g_bl[1] );
  printf(" total gain %d (%f avg) gain/old ratio %f\n", $gs_gain, $gs_gain * 1.0 / $gs_ords, $gs_gain * 1.0 / $gs_old_stall);
  printf(" skipped %d, patched %d, bad %d, bad attrs %d\n", $gsp_skipped, $gsp_patched, $gsp_bad, $gsp_bad_attrs) if defined($opt_P);
}

# -A stat
sub dump_anns
{
  my @tmp = sort { $b->[1] <=> $a->[1] } map { [ $_, $g_ann_stat{$_} ]; } keys %g_ann_stat;
  return unless(scalar @tmp);
  printf("--- Annotated instructions %d:\n", scalar @tmp);
  printf(" %s - %d\n", $_->[0], $_->[1]) for @tmp;
}

# -Y stat
# args: hash reg, header
sub dump_yhash
{
  my($hr, $hdr) = @_;
  return unless(defined $hr);
  my @tmp = sort { $b->[1] <=> $a->[1] } map { [ $_, $hr->{$_} ]; } keys %$hr;
  return unless(scalar @tmp);
  printf("%s (%d):\n", $hdr, scalar @tmp);
  foreach my $ip ( @tmp ) {
    printf("%s\t", $ip->[0]);
    printf("\t") if ( length($ip->[0]) < 8 );
    printf("%d\n", $ip->[1]);
  }
}

# add instruction having req_bit_set and without yield
# arg: ins name, has predicate
sub add_noY
{
  my($iname, $has_p) = @_;
  if ( $has_p ) {
    $g_ynoY_p{$iname}++;
  } else {
    $g_ynoY{$iname}++;
  }
  $g_ystat[3]++;
}

# add instruction having yield without req_bit_set
# arg: ins name, has predicate
sub add_Ynoreq
{
  my($iname, $has_p) = @_;
  if ( $has_p ) {
    $g_ynoreq_p{$iname}++;
  } else {
    $g_ynoreq{$iname}++;
  }
  $g_ystat[2]++;
}

# for -A - check if instruction with offset arg has annotation
sub has_ann {
  return 0 unless defined($g_sann);
  my $off = shift;
  exists $g_sann->{$off};
}

sub has_ulb {
  return undef unless defined($g_ulb);
  my $off = shift;
  return undef unless exists $g_ulb->{$off};
  $g_ulb->{$off}
}

sub has_mbar {
  my $off = shift;
  return undef unless defined($gs_mbar);
  return undef unless( exists $gs_mbar->{$off} );
  $gs_mbar->{$off};
}

# instructions stat
sub add_potential_swap
{
  my($f, $s) = @_;
  my $key = $f->[1] . '+' . $s->[1];
  if ( exists $gi_stat{$key} ) {
    $gi_stat{$key}->[0]++;
  } else {
    $gi_stat{$key} = [ 1, 0 ];
  }
}

sub add_real_swap
{
  my($f, $s) = @_;
  my $key = $f->[1] . '+' . $s->[1];
  if ( exists $gi_stat{$key} ) {
    $gi_stat{$key}->[1]++;
  } else {
    $gi_stat{$key} = [ 0, 1 ];
  }
}

sub add_ins
{
  my $i = shift;
  if ( exists $gi_stat{$i} ) {
    $gi_stat{$i}->[0]++;
  } else {
   $gi_stat{$i} = [ 1, 0 ];
  }
}

sub add_reduced
{
  my $i = shift;
  $gi_stat{$i->[1]}->[1]++;
}

sub dump_stat_list
{
  my($ar, $cb) = @_;
  if ( defined $opt_v ) {
    $cb->($_) for @$ar;
  } else {
    my $lim = scalar @$ar;
    $lim = STAT_LIM if ( $lim > STAT_LIM );
    $cb->($ar->[$_]) for ( 0 .. $lim - 1 );
  }
}

sub dump_ins_stat
{
  my $single_cb = sub {
      my $item = shift;
      printf(" %s - %d\n", $item->[0], $item->[1]);
  };
  if ( defined $opt_s ) {
   my @kw = map { [ $_, $gi_stat{$_} ]; } keys %gi_stat;
   my $cb = sub {
      my $item = shift;
      printf(" %s - %d %d\n", $item->[0], $item->[1]->[0], $item->[1]->[1]);
   };
    printf("--- Potential pairs:\n");
    my @tmp = sort { $b->[1]->[0] <=> $a->[1]->[0] } @kw;
    dump_stat_list(\@tmp, $cb);
    printf("--- Patched pairs:\n");
    @tmp = sort { $b->[1]->[1] <=> $a->[1]->[1] } @kw;
    dump_stat_list(\@tmp, $cb);
    printf("--- Rejected pairs:\n");
    @tmp = sort { $b->[1] <=> $a->[1] } grep { $_->[1]; } map { [ $_->[0], $_->[1]->[0] - $_->[1]->[1] ]; } @kw;
    dump_stat_list(\@tmp, $single_cb);
  } else {
    my @tmp = sort { $b->[1] <=> $a->[1] } map { [ $_, $gi_stat{$_}->[0] ]; } keys %gi_stat;
    printf("--- Total instructions:\n");
    dump_stat_list(\@tmp, $single_cb);
    @tmp = sort { $b->[1] <=> $a->[1] } grep { $_->[1]; } map { [ $_, $gi_stat{$_}->[1] ]; } keys %gi_stat;
    printf("--- Patched instructions:\n");
    dump_stat_list(\@tmp, $single_cb);
  }
}

# args: stall gain, total old stalls in pair from get_old_pair_stall
sub upd_swap_stat
{
  my($gain, $old) = @_;
  $gs_ords++;
  $gs_gain += $gain;
  $gs_old_stall += $old;
}

# arg - one of 3 latency stat, header
sub dump_lstat
{
  my($gls, $hdr) = @_;
  return unless($gls->[0]);
  printf("; -- %s:\n", $hdr) if defined($hdr);
  printf("Missed latency: %d (%f)\n", $gls->[1], $gls->[1] * 1.0 / $gls->[0] ) if ( $gls->[1] );
  # dump missed opcodes
  my $missed = $gls->[3];
  if ( defined($opt_v) && defined($missed) ) {
    my @m = sort { $missed->{$b} <=> $missed->{$a} } keys %$missed;
    if ( scalar @m ) {
      printf(" missed stat:\n");
      printf("  %d - %s\n", $missed->{$_}, $_) for @m;
    }
  }
  printf("Mismatched latency: %d (%f)\n", $gls->[2], $gls->[2] * 1.0 / $gls->[0] ) if ( $gls->[2] );
  my $bad = $gls->[4];
  if ( defined($opt_v) && defined($bad) ) {
    my @m = sort { $bad->{$b} <=> $bad->{$a} } keys %$bad;
    if ( scalar @m ) {
      printf(" bad stalls stat:\n");
      printf("  %d - %s\n", $bad->{$_}, $_) for @m;
    }
  }
}

sub dump_ruc
{
  return unless($gu_max);
  printf("max RUC:%d at %X:\n", $gu_max, $gu_off);
  printf(" %s%d\n", $_ & UR ? 'UR' : 'R', $_ & ~UR) for ( keys %gu_cache );
}

sub dump_rU
{
  return unless($gU_found);
  printf("Found %d reuse cases, solved %d, not found %d, dis fails %d",
    $gU_found, $gU_solved, $gU_not_found, $gU_dis_failed);
  printf(", bad_tabs %s, patched %d", $gU_bad_tabs, $gU_patched) if defined($opt_P);
  printf("\n");
}

sub dump_lat_cmn
{
  my $hr = shift;
  foreach my $addr ( sort { $a <=> $b } keys %$hr ) {
    my $ar = $hr->{$addr};
    printf("; dst %X:\n", $addr);
    foreach my $rec ( @$ar ) {
      printf(";    src %X v %d %s ", $rec->[0], $rec->[1], $rec->[2]);
      dump_ftc(\*STDOUT, $rec->[3]) if ( defined $rec->[3] );
      printf("\n");
    }
  }
}

# dump tracked latency
# arg - block
sub dump_tracked_lat
{
  my $bl = shift;
  my $hr = $bl->[11];
  return unless( defined $hr);
  return unless( scalar keys %$hr ); # no keys - empty
  printf(";;; tracked latency\n");
  dump_lat_cmn($hr);
}

# dump war hash, arg - block
sub dump_war_hash
{
  my $bl = shift;
  my $hr = $bl->[12]->[1];
  return unless( defined $hr);
  return unless( scalar keys %$hr ); # no keys - empty
  printf(";;; WaRs\n");
  dump_lat_cmn($hr);
}

# dump waw hash, arg - block
sub dump_waw_hash
{
  my $bl = shift;
  my $hr = $bl->[12]->[0];
  return unless( defined $hr);
  return unless( scalar keys %$hr ); # no keys - empty
  printf(";;; WaWs\n");
  foreach my $addr ( sort { $a <=> $b } keys %$hr ) {
    my $ar = $hr->{$addr};
    printf("; dst %X:\n", $addr);
    foreach my $rec ( @$ar ) {
      printf(";   old %X %s\n", $rec->[0], $rec->[2]);
    }
  }
}

# dump adjacent pairs for -e option, arg - block
sub dump_rush_e
{
  my $bl = shift;
  return unless ( defined $bl->[20] );
  my $eh = $bl->[20]->[0];
  my @sk = sort { $a <=> $b } keys %$eh;
  return unless(scalar @sk);
  printf(";;; Adjacent pairs\n");
  printf("; %X - %X\n", $eh->{$_}, $_) for @sk;
}

# args: block, off, regs from snap
sub add_ruc
{
  my($block, $off, $rs) = @_;
  return unless defined($rs);
  my $added = 0;
  while( my($r, $flag) = each(%$rs) ) {
    if ( $flag & 0x40 ) {
      $block->[10]->{$r} = $off;
      $added++;
    } else {
      delete $block->[10]->{$r};
    }
  }
  if ( $added ) {
    my $cur_size = scalar keys %{ $block->[10] };
    if ( $cur_size > $gu_max ) {
      $gu_max = $cur_size;
      $gu_off = $off;
      # copy RUC from block to gu_cache
      %gu_cache = %{ $block->[10] };
    }
  }
  $added;
}

=pod

=head1 Config file

To narrow areas of code patching to only specific section(s) or even range(s) of addresses inside section you can apply with -C
option config file - just plain text file describing areas of CUBIN file. Format of this file looks like

=begin text

# comment

# to apply only to specific section
section_name

# to apply to regions from 0 till 0x100 and from 0x200 till 0x300
another_section 0-100 200-300

# remove war regions - after section
-war 0-8 28-30

# remove waw regions - after section
-waw 3c-48

=end text

If no config file was provided - patching will be applied to all sections

If you want exclude anything instead of empty config file you can also pass '-' like -C -

=cut
# args: config file name
sub read_config
{
  my $cname = shift;
  if ( $cname eq '-' ) {
    $has_gcd = -1;
    return 1;
  }
  my $res = 0;
  my $line = 0;
  my($fh, $str, $sname);
  my $get_range = sub {
    my($idx, $what) = @_;
    if ( !defined $sname ) {
       carp("no section name for $what, line $line");
      return undef;
    }
    my $two;
    if ( exists $gc_ranges{$sname} ) {
      $two = $gc_ranges{$sname};
    } else {
      my(@w1, @w2);
      $two = [ \@w1, \@w2 ];
      $gc_ranges{$sname} = $two;
    }
    return $two->[$idx];
  };
  # common code to parse tail
  my $fill_range = sub {
    my($ar, $tail, $what) = @_;
    foreach my $item ( split /\s+/, $tail ) {
      if ( $item !~ /([0-9a-f]+)-([0-9a-f]+)/i ) {
        carp("bad $what syntax at line $line: $item");
        next;
      }
      # some validation
      my $s = hex($1);
      my $e = hex($2);
      if ( $s == $e ) {
        carp("ignore empty $what at line $line: $item");
        next;
      }
      if ( $e > $s ) { push @$ar, [ $s, $e ]; }
      else { push @$ar, [ $e, $s ]; }
    }
  };
  # try open file
  open($fh, '<', $cname) or die("Cannot open config file $cname, $!");
  while( $str = <$fh> ) {
    chomp $str;
    $line++;
    next if ( $str eq '' ); # skip empty lines
    next if ( $str =~ /^\s*#/ ); # comment
    # -war, index 0
    if ( $str =~ /^\s*-war\s+(.*)\s*$/i ) {
      my $ar = $get_range->(0, 'WaR');
      next unless(defined $ar);
      $fill_range->($ar, $1, 'WaR');
      # dump for debugging
      if ( defined $opt_d ) {
        printf("%s wars:\n", $sname);
        printf(" %X-%X\n", $_->[0], $_->[1]) for ( @$ar );
      }
      next;
    }
    # -waw, index 1
    if ( $str =~ /^\s*-waw\s+(.*)\s*$/i ) {
      my $ar = $get_range->(1, 'WaW');
      next unless(defined $ar);
      $fill_range->($ar, $1, 'WaW');
      # dump for debugging
      if ( defined $opt_d ) {
        printf("%s waws:\n", $sname);
        printf(" %X-%X\n", $_->[0], $_->[1]) for ( @$ar );
      }
      next;
    }
    # section without ranges
    if ( $str =~ /^\s*(\S+)\s*$/ ) {
      $res++;
      $gcd{$1} = undef;
      $sname = $1; # store section name for possible -war/-waw
      next;
    }
    if ( $str =~ /^\s*(\S+)\s*(.*)\s*$/ ) {
      $sname = $1;
      my @tmp;
      $fill_range->(\@tmp, $2, 'ranges');
      next if !scalar(@tmp);
      # dump for debugging
      if ( defined $opt_d ) {
        printf("%s:\n", $sname);
        printf(" %X-%X\n", $_->[0], $_->[1]) for ( sort { $a->[0] <=> $b->[0] } @tmp );
      }
      $res++;
      $gcd{$sname} = \@tmp;
      next;
    }
    # bad syntax
    carp("bad syntax at line $line: $str");
    undef $sname;
  }
  # setup has_gcd
  $has_gcd = $res ? $res : -1;
  close $fh;
  $res;
}

sub dummy_yes { 1; }
sub dummy_no  { 0; }

# returns function to filter by offset
# arg: section name
sub filter_gcd
{
  my $sname = shift;
  undef $gc_war;
  undef $gc_waw;
  if ( $has_gcd && exists $gc_ranges{$sname} ) {
    my $two = $gc_ranges{$sname};
    ($gc_war, $gc_waw) = @$two;
  }
  return \&dummy_no if ( $has_gcd < 0 ); # -C - means always no
  return \&dummy_yes if ( !$has_gcd ); # no config means always yes
  return \&dummy_no unless exists($gcd{$sname}); # no such section - always no
printf("filter_gcd %s has_gcd %d\n", $sname, $has_gcd) if defined($opt_d);
  my $ar = $gcd{$sname};
  return \&dummy_yes unless defined($ar); # no ranges - always yes
printf("need closure, size %d\n", scalar @$ar) if defined($opt_d);
  # form closure
  my $check_off = sub {
    my $off = shift;
    for my $r ( @$ar ) {
      return 1 if ( $off >= $r->[0] && $off < $r->[1] );
    }
    0;
  };
  $check_off;
}

# check if instruction at addr has EIATTR_MBARRIER_INSTR_OFFSETS
sub is_mbar
{
  my $addr = shift;
  return 0 unless defined($gs_loffs);
  return 0 unless exists($gs_loffs->{$addr});
  0x39 == $gs_loffs->{$addr};
}

# process swap candidates list - swap instructions and patch usched_info (unless -z option was used)
# arg - block ref, list of swapped instructions in block->[15]
sub post_process_swaps
{
  my $bl = shift;
  my $c_ibt = get_ibt();
  foreach my $sr ( @{ $bl->[15] } ) {
    # sr is ref to [ prev, curr, stall dec ] swap candidates
    # field at index [3] will be flag what to do
    # -1 - nothing, no post processing requires
    # 0 - ignore
    # 1 - apply tail starting from index 4
    $sr->[3] = -1;
    # check if any side has rel
    if ( defined($sr->[0]->[3]) || defined($sr->[1]->[3]) ) {
      if ( defined($sr->[0]->[3]) && defined($sr->[1]->[3]) ) { # both - call swap_rel
         $sr->[3] = 1;
         my $both_rel = sub {
           printf("swap relocs in section %d, %X & %X\n", $gs_rel_idx, $sr->[0]->[0], $sr->[1]->[0]) if defined($opt_v);
           $g_attrs->swap_rel($gs_rel_idx, $sr->[0]->[3]->[0], $sr->[1]->[3]->[0]);
         };
         push @$sr, $both_rel;
       } elsif ( defined($sr->[0]->[3]) ) { # patch prev rel - new offset at curr
         $sr->[3] = 1;
         my $prev_rel = sub {
           printf("patch prev rel at %X section %d\n", $sr->[0]->[0], $gs_rel_idx) if defined($opt_v);
           $g_attrs->patch_foff($gs_rel_idx, $sr->[0]->[3]->[0], $sr->[1]->[0]);
         };
         push @$sr, $prev_rel;
       } else { # patch curr - new offser at prev
         $sr->[3] = 1;
         my $curr_rel = sub {
           printf("patch next rel at %X section %d\n", $sr->[1]->[0], $gs_rel_idx) if defined($opt_v);
           $g_attrs->patch_foff($gs_rel_idx, $sr->[1]->[3]->[0], $sr->[0]->[0]);
         };
         push @$sr, $curr_rel;
       }
    }
    # check if any side has rela
    if ( defined($sr->[0]->[4]) || defined($sr->[1]->[4]) ) {
      if ( defined($sr->[0]->[4]) && defined($sr->[1]->[4]) ) { # both - call swap_rel, it works with rela too
         $sr->[3] = 1;
         my $both_rel = sub {
           printf("swap rela in section %d, %X & %X\n", $gs_rela_idx, $sr->[0]->[0], $sr->[1]->[0]) if defined($opt_v);
           $g_attrs->swap_rel($gs_rela_idx, $sr->[0]->[4]->[0], $sr->[1]->[4]->[0]);
         };
         push @$sr, $both_rel;
       } elsif ( defined($sr->[0]->[4]) ) { # patch prev rela - new offset at curr
         $sr->[3] = 1;
         my $prev_rel = sub {
           printf("patch prev rela at %X section %d\n", $sr->[0]->[0], $gs_rela_idx) if defined($opt_v);
           $g_attrs->patch_foffa($gs_rela_idx, $sr->[0]->[4]->[0], $sr->[1]->[0]);
         };
         push @$sr, $prev_rel;
       } else { # patch curr - new offser at prev
         $sr->[3] = 1;
         my $curr_rel = sub {
           printf("patch next rela at %X section %d\n", $sr->[1]->[0], $gs_rela_idx) if defined($opt_v);
           $g_attrs->patch_foffa($gs_rela_idx, $sr->[1]->[4]->[0], $sr->[0]->[0]);
         };
         push @$sr, $curr_rel;
       }
    }
    # previous & next instructions offsets
    my $p_off = $sr->[0]->[0];
    my $c_off = $sr->[1]->[0];
    # check annotations
    my $as1 = has_ann($p_off);
    my $as2 = has_ann($c_off);
    if ( $as1 != $as2 ) {
      $sr->[3] = 1;
      my $sub_ann;
      if ( $as1 ) {
        $sub_ann = sub {
          printf("patch ann1 for %X to %X\n", $p_off, $c_off) if defined($opt_v);
          $g_attrs->patch_ann($p_off, $c_off);
        };
      } else {
        $sub_ann = sub {
          printf("patch ann2 for %X to %X\n", $c_off, $p_off) if defined($opt_v);
          $g_attrs->patch_ann($c_off, $p_off);
        };
      }
      push @$sr, $sub_ann;
    }
    # check ULB
    my $ulb1 = has_ulb($p_off);
    my $ulb2 = has_ulb($c_off);
    $as1 = defined($ulb1);
    $as2 = defined($ulb2);
    if ( $as1 == $as2 ) {
      if ( $as1 ) { # both instruction has ULB - swap them
        $sr->[3] = 1;
        my $sulb = sub {
          printf("swap ULB for %X - %X\n", $p_off, $c_off) if defined($opt_v);
          $g_attrs->swap_ulb($g_ulb_idx, $p_off, $ulb2, $c_off, $ulb1);
        };
        push @$sr, $sulb;
      }
    } else {
      $sr->[3] = 1;
      my $sub_ulb;
      if ( $as1 ) {
        $sub_ulb = sub {
          printf("patch ulb1 for %X to %X\n", $p_off, $c_off) if defined($opt_v);
          $g_attrs->patch_ulb($g_ulb_idx, $p_off, $c_off);
        };
      } else {
        $sub_ulb = sub {
          printf("patch ulb2 for %X to %X\n", $c_off, $p_off) if defined($opt_v);
          $g_attrs->patch_ulb($g_ulb_idx, $c_off, $p_off);
        };
      }
      push @$sr, $sub_ulb;
    }
    # check INSTR_OFFSETs
    # patch data [ 1, attribute, old offset, new offset ]
    if ( defined($gs_loffs) ) {
      my $p_attr = exists($gs_loffs->{$p_off}) ? 1 : 0;
      my $c_attr = exists($gs_loffs->{$c_off}) ? 1 : 0;
      if ( $p_attr && $c_attr ) {
        # both side has INSTR_OFFSET attributes
        # if they are the same - nothing to do
        if ( $gs_loffs->{$p_off} != $gs_loffs->{$c_off} ) {
          # unfortunatelly no - make patch data for both sides
          $sr->[3] = 1;
          push @$sr, [ 1, $gs_loffs->{$p_off}, $p_off, $c_off ];
          push @$sr, [ 1, $gs_loffs->{$c_off}, $c_off, $p_off ];
        }
      } elsif ( $p_attr ) { # patch attr for prev
        $sr->[3] = 1;
        push @$sr, [ 1, $gs_loffs->{$p_off}, $p_off, $c_off ];
      } elsif ( $c_attr ) { # patch attr for next
        $sr->[3] = 1;
        push @$sr, [ 1, $gs_loffs->{$c_off}, $c_off, $p_off ];
      }
    }
    # finally check IBT
    if ( defined($c_ibt) ) {
      my $p_attr = exists($c_ibt->{$p_off}) ? 1 : 0;
      my $c_attr = exists($c_ibt->{$c_off}) ? 1 : 0;
      if ( $p_attr && $c_attr ) {
        # both side has IBT - no patch needed
        printf("Adjacent pair has IBT at %X, skipping\n", $p_off);
      } elsif ( $p_attr ) { # patch prev IBT
        $sr->[3] = 1;
        my $pleft_ibt = sub {
          print("patch prev IBT at %X to %X\n", $p_off, $c_off) if defined($opt_v);
          $g_attrs->patch_ib_addr($p_off, $c_off);
        };
        push @$sr, $pleft_ibt;
      } elsif ( $c_attr ) { # patch next IBT
        $sr->[3] = 1;
        my $pc_ibt = sub {
          print("patch next IBT at %X to %X\n", $c_off, $p_off) if defined($opt_v);
          $g_attrs->patch_ib_addr($c_off, $p_off);
        };
        push @$sr, $pc_ibt;
      }
    }
  }
  # data for attrs patching, key is attr, value is hash where key is old_addr, value - new_addr
  my %ah;
  # iterate and swap, fill %ah for attributes
  foreach my $sr ( @{ $bl->[15] } ) {
    unless($sr->[3]) {
      $gsp_skipped++;
      next;
    }
    my $p_off = $sr->[0]->[0];
    my $c_off = $sr->[1]->[0];
    # swap - requires offset at prev
    unless ( $g_ced->off( $p_off ) ) {
      carp("post_process_swaps: off($p_off) failed");
      $gsp_bad++;
      next;
    }
    unless( $g_ced->swap( $c_off ) ) {
      printf("post_process_swaps: swap(%X) failed\n", $p_off);
      $gsp_bad++;
      next;
    }
    # patch ushed_info, new stall is curr stall - prev stall
    my $dec_stall = $sr->[2];
    if ( $dec_stall ) {
      my $patched_usched = $sr->[1]->[7]->[1] - $dec_stall;
      printf("decrease %d at %X, patched %d\n", $dec_stall, $p_off, $patched_usched) if defined($opt_v);
      unless ( defined $opt_z ) {
        unless ( $g_ced->patch(USCHED, $patched_usched) ) {
          printf("post_process_swaps: patch stall(%X) failed, dec_stall %d, patched %d\n", $p_off, $dec_stall, $patched_usched);
          $gsp_bad++;
          next;
        }
      }
    }
    $gsp_patched++;
    # we have some tail for post-patching?
    next if ( $sr->[3] < 0 );
    # need patch relocs/attrs/something else
    my $rest = 4;
    my $sr_size = scalar @$sr;
    # there can be several subs
    for ( ; $rest < $sr_size; ++$rest ) {
       my $what = ref $sr->[$rest];
       if ( 'CODE' eq $what ) {
         $gsp_bad_attrs++ unless ( $sr->[$rest]->() );
         next;
       }
       if ( 'ARRAY' ne $what ) {
        carp("unknown post-action $what");
        next;
       }
       last;
    }
    # some attributes - can be several
    for my $i ( $rest .. $sr_size - 1 ) {
      my $ap = $sr->[$i];
      if ( 'CODE' eq ref $ap ) {
        $gsp_bad_attrs++ unless ( $ap->() );
        next;
      }
      my $atr = $ap->[1];
      next unless($atr); # skip zeros
      next unless ( $g_attrs->is_addr_list($atr) );
      if ( exists $ah{$atr} ) {
        my $hr = $ah{$atr};
        $hr->{ $ap->[2] } = $ap->[3];
      } else { # no such attribute yet - add new map
        my %tmp = ( $ap->[2], $ap->[3] );
        $ah{$atr} = \%tmp;
      }
    }
  }
  # patch attributes with batch patch_alist
  if ( keys %ah ) {
    while( my($at, $am) = each %ah ) {
      my $old_at = $g_attrs->grep($at);
      unless( defined $old_at ) {
        printf("Cannot extract attr %X\n", $at);
        next;
      }
      my $at_values = $g_attrs->value($old_at->[0]->{'id'});
      my @new_ar;
      foreach my $off ( @$at_values ) {
        if ( exists $am->{$off} ) {
          push @new_ar, $am->{$off};
        } else {
          push @new_ar, $off;
        }
      }
      # sort
      my @sorted = sort { $a <=> $b } @new_ar;
      printf("patch %d attrs for %X\n", scalar(@sorted), $at) if ( defined $opt_v );
      # finally patch whole attr list
      unless( $g_attrs->patch_alist($old_at->[0]->{'id'}, \@sorted) ) {
        printf("Cannot patch_alist for %X\n", $at);
        $gsp_bad_attrs++;
      }
    }
  }
}

#
# machinery for symbols management
#
sub sym_reset { $gs_cidx = 0; undef $g_start_sym; }

sub sym_name
{
  my $sidx = shift;
  return unless defined($g_syms);
  return unless defined($g_syms->[$sidx]);
  $g_syms->[$sidx]->[0];
}

sub sym
{
  my $sidx = shift;
  return unless defined($g_syms);
  $g_syms->[$sidx];
}

sub setup_syms
{
  my $sidx = shift;
  $gs_cidx = 0;
  return unless defined($g_afsyms);
  @gs_syms = sort { $a->[1] <=> $b->[1] }
   # grep named with right section at [5]
   grep { $_->[5] == $sidx } @$g_afsyms;
  if ( defined $opt_v ) {
    printf(" %d symbols:\n", scalar @gs_syms);
    foreach my $s ( @gs_syms ) {
      printf("  %X type %x size %x %s\n", $s->[1], $s->[4], $s->[2], $s->[0]);
    }
  }
}

sub dump_sym_attr
{
  my $sym = shift;
  return unless defined($g_gattrs);
  return unless exists($g_gattrs->{$sym->[7]});
  my $ar = $g_gattrs->{$sym->[7]};
  return if ( 'ARRAY' ne ref $ar );
  printf("; REGCOUNT %d\n", $ar->[0]) if $ar->[0];
  printf("; Frame Size %X\n", $ar->[1]) if $ar->[1];
  printf("; min stack_size %X\n", $ar->[2]) if $ar->[2];
  printf("; max stack_size %X\n", $ar->[3]) if $ar->[3];
}

sub dump_sym_cmn
{
  my $sym = shift;
  # global?
  printf("\t.global %s\n", $sym->[0]) if ( STB_GLOBAL == $sym->[3] );
  # size
  printf("\t.size %X\n", $sym->[2]) if ( $sym->[2] );
  dump_sym_attr($sym);
  $g_currsym = $sym; # store latest symbol index
  $g_start_sym = $g_currsym if( !defined($g_start_sym) || same_syms($g_start_sym, $g_currsym) );
  # dump name label
  printf("%s:\n", $sym->[0]);
}

sub check_sym
{
  my $off = shift;
  my $res = 0;
  return if ( $gs_cidx >= scalar(@gs_syms) );
  while ( $gs_syms[$gs_cidx]->[1] <= $off ) {
    dump_sym_cmn($gs_syms[$gs_cidx]);
    $res++;
    last if ( ++$gs_cidx >= scalar(@gs_syms) );
  }
  $res;
}

# skip all symbols below boff, dump symbols up to off
sub head_syms
{
  my( $block_off, $off ) = @_;
  return if ( $gs_cidx >= scalar(@gs_syms) );
  # skip till block_off
  while ( $gs_syms[$gs_cidx]->[1] < $block_off ) {
    return if ( ++$gs_cidx >= scalar(@gs_syms) );
  }
  my $res = check_sym($off);
  $g_cycls[4]++ if $res;
  $res;
}

# put first found symbol to br[off+2]
sub gcheck_sym
{
  my($br, $off) = @_;
  my $latch = 0;
  return if ( $gs_cidx >= scalar(@gs_syms) );
  while ( $gs_syms[$gs_cidx]->[1] <= $off ) {
    unless ( $latch ) {
      $br->{$off+2} = $gs_cidx;
      $latch++;
    }
    last if ( ++$gs_cidx >= scalar(@gs_syms) );
  }
  return $latch;
}

# some functions can have aliases or several weak symbols
# to check if 2 symbols point to ther same address we should check their addresses (index 1) and sections (index 5)
# args: old symbol, new symbol
sub same_syms
{
  my($os, $ns) = @_;
  $os->[1] == $ns->[1] && $os->[5] == $ns->[5];
}

# lame binary search in compound array
# args: ref to array, index of field to compare, target
sub bin_sa
{
  my($ar, $idx, $what) = @_;
  my $low = 0;
  my $high = scalar(@$ar) - 1; # Index of the last element
  while ($low <= $high) {
     my $mid = int(($low + $high) / 2.0); # Calculate the middle index
     if ($ar->[$mid]->[$idx] == $what) {
        return wantarray ? ($mid, $ar->[$mid]) : $mid; # Target found
     } elsif ($ar->[$mid]->[$idx] < $what) {
        $low = $mid + 1; # Target is in the upper half
     } else {
        $high = $mid - 1; # Target is in the lower half
     }
  }
  undef;
}

# lame binary search in array
# args: ref to array, sub with <=> like result against current array item, target
sub bin_sac
{
  my($ar, $cb, $what) = @_;
  my $low = 0;
  my $high = scalar(@$ar) - 1; # Index of the last element
  while ($low <= $high) {
     my $mid = int(($low + $high) / 2.0); # Calculate the middle index
     my $res = $cb->($ar->[$mid], $what);
     if (!$res) {
        return wantarray ? ($mid, $ar->[$mid]) : $mid; # Target found
     } elsif ($res < 0) {
        $low = $mid + 1; # Target is in the upper half
     } else {
        $high = $mid - 1; # Target is in the lower half
     }
  }
  undef;
}

sub dump_ext
{
  my $ext_idx = shift;
  my $exts = $g_attrs->value($ext_idx->{'id'});
  return unless defined($exts);
  printf(" %d externals:\n", scalar @$exts);
  foreach my $i ( @$exts ) {
    printf("  %d", $i);
    my $sn = sym_name($i);
    if ( defined $sn ) { printf(" %s\n", $sn); }
    else { printf("\n"); }
  }
}

sub dump_cparams
{
  $gs_cb_off = $g_attrs->cb_off();
  $gs_cb_size = $g_attrs->cb_size();
  my $cnt = $g_attrs->params_cnt();
  @gs_cbs = ();
  return unless $cnt;
  printf("; %d CParams off %X:\n", $cnt, $gs_cb_off);
  my @tmp;
  for ( my $ci = 0; $ci < $cnt; ++$ci ) {
    my $c = $g_attrs->param($ci);
    next unless defined($c);
    printf(";  [%d] ord %d off %X size %X\n", $ci, $c->{'ord'}, $c->{'off'}, $c->{'size'});
    $c->{'off'} += $gs_cb_off;
    push @tmp, [ $c->{'off'}, $c ];
  }
  @gs_cbs = sort { $a->[0] <=> $b->[0] } @tmp;
}

# return ref to cparam hash at index $off or undef
sub find_cparam($)
{
  my $off = shift;
  return unless defined($gs_cb_off);
  return unless scalar(@gs_cbs);
  return if ( $off < $gs_cb_off );
  foreach my $c ( @gs_cbs ) {
    return $c->[1] if ( $off >= $c->[0] && $off < ($c->[0] + $c->[1]->{'size'}) );
  }
  undef;
}

sub dump_rels
{
  my($pfx, $s_idx, $r_idx) = @_;
  my %rels;
  my $is_a = $pfx =~ /A$/;
  my $rsub = $is_a ? \&read_rela : \&read_rel;
  my $res = $rsub->($g_attrs, $g_elf, $s_idx, \%rels);
  if ( $is_a ) {
    $gs_rela = $res ? \%rels: undef;
  } else {
    $gs_rel = $res ? \%rels: undef;
  }
  return if ( !$res );
  printf(" %s %d: %d\n", $pfx, $r_idx, $res);
  foreach my $r ( sort { $a <=> $b } keys %rels ) {
    printf("  %X [%d] type %d", $r, $rels{$r}->[0], $rels{$r}->[2]);
    my $rname = $g_ced->reloc_name($rels{$r}->[2]);
    printf(" %s", $rname) if ( defined $rname );
    $rname = sym_name($rels{$r}->[1]);
    if ( defined $rname ) { printf(" %s", $rname); }
    # addend
    if ( $is_a && $rels{$r}->[3] ) {
      printf(" add %X", $rels{$r}->[3]);
    }
    printf("\n");
  }
}

# check if some offset has reloc
# returns (reloc, is_rela)
sub has_rel($)
{
  my $off = shift;
  if ( defined $gs_rel ) {
    return ($gs_rel->{$off}, 0) if exists($gs_rel->{$off});
  }
  if ( defined $gs_rela ) {
    return ($gs_rela->{$off}, 1) if exists($gs_rela->{$off});
  }
  (undef, 0);
}

sub get_ins_cb0
{
  my $res = $g_ced->ins_cbank();
  return unless defined($res);
  return if ( $res->[0] ); # not const bank 0
  return unless defined($res->[1]);
  $res->[1];
}

# scheduler context
# for old 64/88 bit SM has 'dual' field
# for -b option this is just map where key is barrier index and value is [ offset, R/W ]
# current stall rolling sum stored in 'roll' field
# current stall count in field 'curr', previous in 'prev'
# for new 88/128 bit stall count for barriers insts map in field 'c', key is offset
sub make_sctx
{
  my %res;
  $res{'dual'} = 0 if ( $g_w < 128 );
  $res{'roll'} = 0;
  if ( $g_w > 64 ) {
    my %c;
    $res{'c'} = \%c;
  }
  \%res;
}

# to check if this is first or second instr in dual pair
# warning: must be called before get_dual - specificaly in process_sched
sub check_dual
{
  my $ctx = shift;
  return 0 if ( $g_w == 128 );
  $ctx->{'dual'} ? 2 : 0;
}

# popcnt of wait db
sub wait_popcnt {
  my $v = shift;
  my $mask = 1;
  my $res = 0;
  for my $i ( 0 .. 5 ) {
    ++$res if ( $v & $mask );
    $mask <<= 1;
  }
  $res;
}

# get current dual state and update it for next instruction
sub get_dual
{
  my $ctx = shift;
  return 0 if ( $g_w == 128 );
  return 0 if ( !$ctx->{'dual'} );
  return 1 if ( 1 == $ctx->{'dual'}++ );
  $ctx->{'dual'} = 0;
  2;
}

sub get_spfx
{
  my $dual = shift;
  return ' ' if ( $g_w == 128 );
  return '   ' if ( 1 != $dual );
  ' { ';
}

sub get_ssfx
{
  my $dual = shift;
  return ' ' if ( $g_w == 128 );
  return ' } ' if ( 2 == $dual );
  ' ';
}

sub add_barstat
{
  my($iname, $ar) = @_;
  if ( exists $g_barstat{$iname} ) {
    my $old = $g_barstat{$iname};
    $old->[$_] += $ar->[$_] for ( 0..2 );
  } else {
    $g_barstat{$iname} = $ar;
  }
}

# to stop changing this stat at every run - no while each anymore
# only sorted instruction names
sub dump_barstat
{
  return unless(keys %g_barstat);
  print("--- bar stat\twait\tread\twrite\n");
  foreach my $name ( sort keys %g_barstat ) {
    my $ar = $g_barstat{$name};
    printf("%s:\t", $name);
    printf("\t") if ( length($name) < 8 );
    printf("%d\t%d\t%d\n", $ar->[0], $ar->[1], $ar->[2]);
  }
}

# check bitset of barriers to wait
sub check_wait
{
  my($watdb, $sctx, $curr_stall) = @_;
  my $res = 0;
  for my $i ( 0 .. 5 ) {
    my $mask = 1 << $i;
    if ( $watdb & $mask ) {
      $res++;
      if ( exists $sctx->{$i} ) {
        printf("; wait %d (%s) at %X", $i, $sctx->{$i}->[1], $sctx->{$i}->[0]);
        printf(" stall diff %d", $curr_stall - $sctx->{'c'}->{ $sctx->{$i}->[0] });
        printf("\n");
      }
      delete $sctx->{$i};
    }
  }
  $res;
}

# prepare sched data in block for next instruction - swap array from 4 to 6 and map from 5 to 7
sub sched_next
{
  my $b = shift;
  $b->[6] = $b->[4];
  $b->[4] = undef;
  $b->[7] = $b->[5];
  $b->[7] = undef;
}

# check if array at index ai waits some barriers map at index mi
sub sched_cross_check
{
  my($b, $ai, $mi, $what) = @_;
  return 0 if ( !defined($b->[$ai]) || !defined($b->[$mi]) );
  my $ar = $b->[$ai];
# print 'cross_check ', Dumper($b->[$ai], $b->[$mi]);
  for my $i ( 0..5 ) {
    next unless($ar->[$i]);
    return $what if exists($b->[$mi]->{$i});
  }
  0;
}

# check if two adjacent instructions share common barriers
sub sched_check
{
  my $b = shift;
  my $res = sched_cross_check($b, 4, 7, 1);
  $res = sched_cross_check($b, 6, 5, 2) unless $res;
  sched_next($b);
  $res;
}

# args: block, index, value
sub store_s_idx($$$)
{
  my($block, $idx, $v) = @_;
  return unless defined($block);
  return if ( !defined($opt_s) && !defined($opt_l) );
  my $ar = $block->[13];
  $ar->[$idx] = $v;
  1;
}

# works only with -l option
# arg - item from block->[18]
sub lat_stall
{
  my $il = shift;
  $il->[1]->[3];
}

# args: block, current stall, current latency, is_dual
sub store_lat($$$$)
{
  my($block, $stall, $lat, $is_d) = @_;
  my $ld = $block->[16]; # latency data
  # $ld->[0] += $stall unless($is_d);
  if ( defined($opt_l) ) {
    my @curl = ( $ld->[0], $lat, $ld->[3], $stall );
    $ld->[4] = \@curl; # store current pair
    # store in ld->[5], key is instruction offset in ld->[3]
    $ld->[5]->{ $ld->[3] } = \@curl if defined($lat);
  }
  # dump
  printf("; %d ", $ld->[0]);
  if ( defined $lat ) {
    printf("latency %d next %d\n", $lat, $ld->[0] + $lat);
    $ld->[1] = $lat;
  } else {
    printf("UNKNOWN_LAT\n");
    $ld->[2] |= 1;
  }
  $ld->[0] += $stall unless($is_d);
}

# check if current instruction is LD/ST
sub is_ld_st
{
  my $what = shift;
  return ( $what->[1] =~ /^U?(?:LD|ST)[LGS]/ );
}

# ripped from cuda-gdb/gdb/cuda/cuda-asm.c function cuda_instruction::eval_is_control_flow
my %s_cf = (
 'BRA' => 0,
 'BRX' => 0,
 'JMP' => 0,
 'JMX' => 0,
 'RET' => 0,
 'BRK' => 0,
 'CONT' => 0,
 'SSY' => 0,
 'BSSY' => 0, # bd
 'BPT' => 0,
 'EXIT' => 0,
 'SYNC' => 0,
 'BSYNC' => 0, # bd
 'BREAK' => 0, # bd
 'KILL' => 0,
 'NANOSLEEP' => 0,
 'RTT' => 0,
 'WARPSYNC' => 0,
 'YIELD' => 0,
 'BMOV' => 0, # bd
 'RPCMOV' => 0,
 'ACQBULK' => 0,
 'ENDCOLLECTIVE' => 0,
);

# arg - properties of instruction, verbose flag
sub is_cf
{
  my($what, $verb) = @_;
  return 0 unless defined($what);
  return 0 unless exists( $s_cf{$what->[1]} );
  return 1 unless($verb);
  printf("CF: %s\n", $what->[1]) unless( $s_cf{$what->[1]} );
  $s_cf{$what->[1]}++;
  1;
}

# check if current instruction cannot be swapped
# arg - properties of instruction
sub denied_swap
{
  my $what = shift;
  return 0 if ( defined $opt_a );
  # intra-warp instructions
  return 1 if ( $what->[1] =~ /BAR/ || $what->[1] =~ /SHFL/ || $what->[1] =~ /SYNCS/ );
  return 1 if ( $what->[1] =~ /ELECT/ || $what->[1] =~ /VOTE/ || $what->[1] =~ /UTCATOMSWS/ || $what->[1] =~ /USETMAXREG/ );
  # some instructions falls anyway
  return 1 if ( $what->[1] =~ /LEA/ || $what->[1] =~ /MUFU/ );
  # seems that ptxas inserts dummy plop3 after mad.wide and logic try to swap them
  return 1 if ( $what->[2] =~ /MAD\.WIDE/ );
  0;
}

# args: curr prev
sub inter_CC
{
  my($c, $p) = @_;
  return 0 if ( !defined($c->[13]) && !defined($p->[13]) );
  return 1 if ( defined($c->[13]) && ($c->[13] & 2));
  return 1 if ( defined($p->[13]) && ($p->[13] & 2));
  0;
}

# check if instruction has RELA of denied type (or must be skipped for zero DO_RELA)
sub has_rela {
  my $inst = shift;
  return 0 unless defined($inst->[4]);
  return 1 unless ( DO_RELA );
  # reloc type at index 2, 0x28 - R_CUDA_PCREL_IMM24_26, 0x29 - R_CUDA_PCREL_IMM24_23
  $inst->[4]->[2] == 0x28 || $inst->[4]->[2] == 0x29;
}

# check if two adjacent instructions can be swapped
# Warning! this function should be called after checking that they are truly independent - it just estimate if they can be swapped
# args: block ref
# returns stall gains
sub can_swap
{
  my $b = shift;
  return unless defined($b);
  return if ( !defined($b->[13]) || !defined($b->[14]) );
  my $curr = $b->[13];
  my $prev = $b->[14];
  return if ( !scalar(@$curr) || !scalar(@$prev) );
  # check if any of instructions
  # 1) dual
  return 0 if ( $curr->[8] || $prev->[8] );
  # 2) brt
  return 0 if ( $curr->[5] || $prev->[5] );
  # 2.1) has branch like BSSY
  return 0 if ( $curr->[9] || $prev->[9] );
  # 2.2) atomic CAS
  return 0 if ( $curr->[16] || $prev->[16] );
  # 2,4) one of instructions is ENDING_INST
  return 0 if ( $curr->[14] || $prev->[14] );
  # 2.5) one of instructions is Delay Plop
  return 0 if ( $curr->[20] || $prev->[20] );
  # 2.6) one of instructions is MBAR
  return 0 if ( is_mbar($curr->[0]) || is_mbar($prev->[0]) );
  # 2.7) one of instructions is DEPBAR
  return 0 if ( $curr->[21] || $prev->[21] );
  # 3) has rela
  return 0 if ( has_rela($curr->[4]) || has_rela($prev->[4]) );
  # 4) share CC on old SMs
  return 0 if ( inter_CC($curr, $prev) );
  # 5) one of instructions scbd is SINK
  return 0 if ( (defined($curr->[15]) && 3 == $curr->[15]) ||
                (defined($prev->[15]) && 3 == $prev->[15]) );
  # check cond
  if ( defined($curr->[6]) && defined($prev->[6]) ) {
   return 0 if ( $curr->[6] != $prev->[6] );
  }
  # if they have cond - check that they are the same
  if ( $curr->[6] ) {
    return 0 if ( $curr->[2] !~ /^@(\!?\w+)/ );
    my $c_cond = $1;
    return 0 if ( $prev->[2] !~ /^@(\!?\w+)/ );
    return 0 unless ( $c_cond eq $1 );
  }
  # if adjacent instructions belong to the same Virtual Queue (VQ stored at index 10)
  # hopefully in this case ptxas already made optimization and we can skip them
  # remove check below if this assumption is wrong
  if ( defined($curr->[10]) and defined($prev->[10]) ) {
    return 0 if ( $curr->[10] eq $prev->[10] );
  }
  # both instructions are ld/st of the same type
  # see details in paper https://arxiv.org/html/2501.08071v1 p3.5
  return 0 if ( is_ld_st($curr) && is_ld_st($prev) ); # && $curr->[1] eq $prev->[1] );
  return 0 if ( denied_swap($curr) || denied_swap($prev) );
  return 0 if ( is_cf($curr, $opt_v) || is_cf($prev, $opt_v) );
  # apply config
  return 0 unless( $gcdf->($curr->[0]) );
  return 0 unless( $gcdf->($prev->[0]) );
  # some additional checks
  unless( defined $opt_a ) {
    # It’s questionable idea, but I don’t see sence in swapping adjacent identical instructions
    return 0 if ( $curr->[1] eq $prev->[1] );
  }
  # check if we can get some gain from swapping
  my $res;
  if ( defined($curr->[11]) ) {
    return 0 unless defined($opt_m);
    $res = $curr->[7]->[0] - $curr->[11]; # current stall - min wait
    return 0 if ( $res <= 0 );
    $res = GAIN_LIMIT if ( $res > GAIN_LIMIT );
  } else {
    $res = stall_gain($prev, $curr);
  }
  return 0 unless ( $res );
printf("Gain %d for %X\n", $res, $curr->[0]) if defined($opt_v);
  my $new_usched = $curr->[7]->[0] - $res;
  # check min_wait for current instruction at ->[11]
  if ( defined($curr->[11]) ) {
    return 0 if ( $new_usched < $curr->[11] );
  }
  # check usched_info if we really can patch
  if ( defined $curr->[12] ) {
#  print 'US12:', $curr->[7], ' ', Dumper($curr->[12]);
    return 0 unless( exists $curr->[12]->{$new_usched} );
  }
  $res;
}

# args: prev curr
sub stall_gain
{
  my($p, $c) = @_;
  my $res = $c->[7]->[0] - $p->[7]->[0];
  if ( $res < 0 ) {
    printf("neg stall: %d vs %d\n", $c->[7]->[0], $p->[7]->[0]) if defined($opt_v);
    return 0;
  }
  # temporary hack
  return GAIN_LIMIT if ( $res > GAIN_LIMIT );
  $res;
}

=pod

=head1 Notes about independent instructions

They does not have transitive relation. Lets illustate this on simple example - we have 3 consecutive instructions:

=begin text

 instruction A sets some read/write barrier X
 instruction B independent from instruction A
 instruction C independent from instruction B, wait on barrier X

=end text

It's easy to see that despite the fact that A & B independent and B & C independent too A & C are not independent

=cut

sub vq_name
{
  my $it = shift;
  return '' unless defined($it->[10]);
  $it->[10];
}

# for debugging
# arg - block
sub dump_swap_list
{
  my $b = shift;
  return unless(defined $b->[15]);
  foreach my $item ( @{ $b->[15] } ) {
    printf("swap_list %X (%s) stall %d <-> %X (%s) stall %d gain %d\n",
      $item->[0]->[0], vq_name($item->[0]), $item->[0]->[7]->[0],
      $item->[1]->[0], vq_name($item->[1]), $item->[1]->[7]->[0], $item->[2]);
  }
}

# args: offset, sched ctx, block
sub process_sched
{
  my($off, $sctx, $b) = @_;
  my $ctrl;
  my $is_dual = 0;
  my $stall = 0;
  my $lat = $g_ced->ins_lat();
  # set instruction offset in latency data
  $b->[16]->[3] = $off;
  if ( $g_w == 64 ) {
    $ctrl = $g_ced->ctrl();
    # from Understanding the GPU Microarchitecture to Achieve Bare-Metal Performance Tuning:
    #  bits 0-3 indicate the number of stall cycles before issuing the next instruction.
    #  0x2n means a warp is suspended for n cycles before issuing the next instruction, where n = 0, 1, . . . , 15.
    #  0x20 means the single-issue mode, while 0x04 means the dual-issue mode
    $stall = $ctrl & 0x2f;
    $is_dual = $stall == 0x4;
    $stall &= 0xf; # bit 0..3
    store_s_idx($b, 7, [ $stall, $g_ced->get(USCHED)] );
    store_s_idx($b, 8, $is_dual || check_dual($sctx));
    store_lat($b, $stall, $lat, $is_dual);
    if ( defined $opt_b ) {
      # previous & current stall
      $sctx->{'prev'} = $sctx->{'curr'};
      $sctx->{'curr'} = $stall;
      # update rolling stall count
      $sctx->{'roll'} += $stall;
      # dump current stall counts
      printf("; stall %d total %d ctrl %X\n", $stall, $sctx->{'roll'}, $ctrl);
    }
  } else {
    $ctrl = $g_ced->cword();
    # low 5 bits
    if ( $g_w == 88 ) {
      $is_dual = $g_ced->ins_dual();
      my $dv = $is_dual || check_dual($sctx);
      store_s_idx($b, 8, $dv) if ( $dv );
    }
    # render
    if ( defined($opt_Y) || defined($opt_b) || in_lmode() ) {
      my @stat = (0, 0, 0);
      my $curr_stall = $sctx->{'roll'};
      my $s = $g_ced->render_cword($ctrl);
      $stall = ($ctrl & 0x0000f);
      store_s_idx($b, 7, [ $stall, , $g_ced->get(USCHED)]);
      store_lat($b, $stall, $lat, $is_dual);
      # previous & current stall
      $sctx->{'prev'} = $sctx->{'curr'};
      $sctx->{'curr'} = $stall;
      # dump current stall counts
      printf("; stall %d total %d cword %X %s\n", $stall, $curr_stall, $ctrl, $s);
      # track barriers - ripped from maxas printCtrl
      my $wrtdb = ($ctrl & 0x000e0) >> 5;  # 3bit write dependency barrier
      my $readb = ($ctrl & 0x00700) >> 8;  # 3bit read  dependency barrier
      my $watdb = ($ctrl & 0x1f800) >> 11; # 6bit wait on dependency barrier
      if ( defined $opt_Y ) {
        my $yield = ($ctrl & 0x00010) >> 4;
        $yield = $yield ? 0 : 1;
        roll_y($off, $yield, $stall);
        add_Ynoreq($g_ced->ins_name(), $g_ced->has_pred()) if ( $yield && !$watdb );
        add_noY($g_ced->ins_name(), $g_ced->has_pred()) if ( !$yield && $watdb );
        $g_ystat[0]++;
        # dump to csv
        if ( defined $g_ycsv && !$is_dual ) {
          my $mw = $g_ced->ins_min_wait();
          printf($g_ycsv "%d,%s,%d,%d,%d,%d,%d,%d,%d\n", $yield, $g_ced->ins_name(), $wrtdb != 7, $readb != 7, wait_popcnt($watdb), 
           $stall, defined($mw) ? $mw : 0, $is_dual, $g_ced->ins_latency());
        }
      }
      # store sched data in block - array at index 4, map at 5
      if ( defined $b ) {
        my $ar;
        if ( $watdb ) {
          store_s_idx($b, 17, $watdb);
          $ar = [ (0) x 6 ];
          for my $idx ( 0..5 ) {
            $ar->[$idx] = 1 if ( $watdb & (1 << $idx) );
          }
        }
        # store wait array
        $b->[4] = $ar;
        if ( $wrtdb != 7 || $readb != 7 ) {
          my %mb;
          $mb{$wrtdb} = 1 if ( $wrtdb != 7 );
          $mb{$readb} = 1 if ( $readb != 7 );
          $b->[5] = \%mb;
        } else { $b->[5] = undef; }
      }
      # check barriers - if watdb non-zero
      if ( $watdb ) {
        $stat[0] = 1;
        check_wait($watdb, $sctx, $curr_stall);
      }
      if ( $wrtdb != 7 ) { $sctx->{$wrtdb} = [ $off, 'W' ]; $stat[2] = 1; }
      if ( $readb != 7 ) { $sctx->{$readb} = [ $off, 'R' ]; $stat[1] = 1; }
      # debpar has barrier index in field sbidx & wait mask in in scoreboard_list (dep_scbd in SM5xx)
      my $sbidx = $g_ced->get('sbidx');
      if ( defined($sbidx) ) {
        $stat[0] = 1;
        if ( exists $sctx->{$sbidx} ) {
          printf("; sync %d (%s) at %X", $sbidx, $sctx->{$sbidx}->[1], $sctx->{$sbidx}->[0]);
          printf(" stall diff %d", $curr_stall - $sctx->{'c'}->{ $sctx->{$sbidx}->[0] });
          printf("\n");
        }
        delete $sctx->{$sbidx};
        # check bitset
        my $bm = $g_ced->get('scoreboard_list');
        $bm = $g_ced->get('dep_scbd') unless defined($bm);
        check_wait($bm, $sctx, $curr_stall) if ( $bm );
      }
      add_barstat($g_ced->ins_name(), \@stat) if ( $stat[0] or $stat[1] or $stat[2] );
      # update rolling stall count
      $sctx->{'roll'} += $stall unless $is_dual;
      # and store in 'c' if need
      $sctx->{'c'}->{$off} = $sctx->{'roll'} if ( $wrtdb != 7 || $readb != 7 );
    }
  }
  # store dual flag in sched ctx
# printf(" dual %d %d\n", $is_dual, $sctx->{'dual'});
  $sctx->{'dual'} = 1 if ( $is_dual && !$sctx->{'dual'} );
}

sub is_skip { $g_ced->ins_false() || 'NOP' eq $g_ced->ins_name(); }

# args: is_rela, ref to rel
# warning - don't put new line at the end
sub dump_rel_with_off
{
  my($is_a, $rel) = @_;
  printf("; has reloc%s type %X", $is_a ? 'a' : '', $rel->[2]);
  # try find field offset for this reloc
  my $f_off = rel2foff($rel->[2]);
  return unless defined($f_off);
  printf(" field offset %d", $f_off);
  # field name at offset
  my $fname = $g_ced->field_at($f_off);
  return unless defined($fname);
  printf(" %s", $fname);
  # field value
  my $v = $g_ced->get($fname);
  return unless defined($v);
  print ' ', $v;
}

# track adjacent pairs
# args: off, block, reg track
sub check_rush_e
{
  my($off, $bl, $rt) = @_;
  my $curr = $g_ced->get_pred();
  unless( defined $curr ) {
    $bl->[20]->[1] = undef;
    return;
  }
  my $old = $bl->[20]->[1];
  if ( defined $old ) {
    # compare predicate at [1] and different condition at [0]
    if ( $old->[1] == $curr->[1] && $old->[0] != $curr->[0] ) {
      my $mr = $bl->[20]->[0];
      $mr->{$off} = $bl->[20]->[2];
      $ge_stat[0]++;
    }
  }
  # finally check if current instruction patches it's predicate
  if ( $rt->p_write($curr->[1]) ) {
    $bl->[20]->[1] = undef;
    return;
  }
  # store for next iteration
  $bl->[20]->[1] = $curr;
  $bl->[20]->[2] = $off;
}

# main horror - dump single instruction and store data for analysis
# args: offset, sched context, block (or undef), reg track
# returns 0 if this instruction should be skipped
sub dump_ins
{
  my($off, $sctx, $block, $rt) = @_;
  my $brt = $g_ced->ins_brt();
  my $scbd = $g_ced->ins_scbd();
  my $scbd_type = $g_ced->ins_scbd_type() || is_bb_end();
  my $mw = $g_ced->ins_min_wait();
  my $i_text = $g_ced->ins_text();
  my $i_type = $g_ced->ins_itype();
  my $sidl = $g_ced->ins_sidl();
  my $dp = $g_ced->delay_plop();
  my $cc = 0;
  $cc = 1 if ( $g_ced->get('TestCC') || $g_ced->grep_pred('DOES_READ_CC') );
  $cc |= 2 if ( $g_ced->get('writeCC') );
  if ( defined $opt_v ) {
    my $cl = $g_ced->ins_class();
    my $ln = $g_ced->ins_line();
    printf("; %s line %d", $cl, $ln);
    printf(" ALT") if ( $g_ced->ins_alt() );
    printf(" Brt %d (%s)", $brt, brt_name($brt)) if $brt;
    printf(" Sidl %s", $sidl) if $sidl;
    printf(" Scbd %d (%s)", $scbd, scbd_name($scbd)) if $scbd;
    printf(" Scbd_type %s (%s)", $scbd_type, scbd_type_name($scbd_type)) if $scbd_type;
    printf(" min_wait: %d", $mw) if $mw;
    printf(" CC %d", $cc) if $cc;
    printf(" IType %d (%s)", $i_type, IType_name($i_type)) if ( $i_type );
    printf(" DelayPlop") if ( $dp );
    printf("\n");
  }
  if ( defined $opt_g ) {
    my $ar = $block->[13];
    $ar->[0] = $off;
    $ar->[1] = $g_ced->ins_name();
    $ar->[5] = $brt;
    $ar->[6] = $g_ced->has_pred();
    $ar->[9] = $brt ? 1 : $g_ced->ins_branch();
  }
  # store data for -s
  if ( defined($block) && ( defined($opt_s) || defined($opt_l) ) ) {
    my $ar = $block->[13];
    add_ins($ar->[1]) if defined($opt_S);
    $ar->[2] = $i_text;
    $ar->[11] = $mw if ( $mw );
    if ( defined($opt_s) || defined($opt_p) ) {
      $ar->[10] = $g_ced->grep_pred("VQ");
      $ar->[12] = $g_ced->check_tab(USCHED, 1);
      $ar->[13] = $cc if $cc;
      $ar->[20] = $dp;
      $ar->[21] = is_depbar();
      if ( defined($scbd_type) && (3 == $scbd_type) ) { # 3 - BB_ENDING_INST
        # check if this is unconditional bb_end
        $ar->[14] = !( $g_ced->has_pred() );
      }
      $ar->[15] = $scbd if ( $scbd );
      $ar->[16] = $sidl =~ /_CAS$/ if ( $sidl );
    }
  }
  # is empty instruction - nop or with !@PT predicate
  my $skip = is_skip();
  # check instr for label
  if ( !$skip ) { # && $brt != Cubin::Ced::BRT_RETURN ) {
    my($rel, $is_a) = has_rel($off);
    # store data for -s
    if ( defined($block) && defined($opt_s) && defined($rel) ) {
      my $ar = $block->[13];
      if ( $is_a ) { $ar->[4] = $rel; }
      else { $ar->[3] = $rel; }
    }
    # ignore instr having relocs
    unless($rel) {
      unless( defined $block ) {
        my $addl = $g_ced->ins_clabs();
        if ( defined($addl) ) {
          printf(" ; add label %X\n", $addl) if defined($opt_v);
          $gs_loffs->{$addl} = 0;
        }
      }
    }
    if ( defined($rel) && defined($opt_v) ) {
      dump_rel_with_off($is_a, $rel);
      printf("\n");
    }
  }
  # dump label for current instr
  if ( defined($gs_loffs) && exists($gs_loffs->{$off}) ) {
    my $l = $gs_loffs->{$off};
    if ( !$l ) { printf("LABEL_%X:\n", $off); }
    else { printf("LABEL_%X: ; %s\n", $off, $g_attrs->attr_name($l)); }
  }
  # check for unconditional EXIT
  if ( defined($block) && defined($block->[13]) ) {
    my $ar = $block->[13];
    # [6] is has_pred
    if ( !$ar->[6] ) {
      $block->[17] = 1 if ( $ar->[1] eq 'EXIT' || 2 == $brt ); # RETURN
    }
  }
  # process scheduling/find dual instr
  process_sched($off, $sctx, $block);
  my $dual = get_dual($sctx);
  if ( has_ann($off) ) {
    $g_ann_stat{ $g_ced->ins_name() }++;
    printf("; ANN\n");
  }
  my $ulb = has_ulb($off);
  printf("; ULB %X\n", $ulb) if ( defined($ulb) );
  my $mbar = has_mbar($off);
  if ( defined $mbar ) {
    printf("; MBAR reg %d mem %X mask %X ureg %d\n", $mbar->[0], $mbar->[1], $mbar->[2], $mbar->[3]);
  }
  # dump body
  printf("/*%X*/%s", $off, get_spfx($dual));
  printf("%s%s;", $i_text, get_ssfx($dual));
  if ( $skip ) {
    printf("\n");
    return 0;
  }
  # track regs
  if ( defined $rt ) {
    $g_ced->track($rt);
    check_rush_e($off, $block, $rt) if defined($block->[20]);
  }
  # check LUT
  my $lut = $g_ced->has_lut();
  if ( defined($lut) ) {
    printf(" LUT %x: %s", $lut, $g_ced->lut($lut));
  }
  printf("\n");
  # check const bank
  my $cb0 = get_ins_cb0();
  if ( defined $cb0 ) {
    printf("; CB %X", $cb0);
    my $cp = find_cparam($cb0);
    if ( defined $cp ) {
      printf(" param off %X ord %d size %X", $cp->{'off'}, $cp->{'ord'}, $cp->{'size'});
    } else {
      my $name = $g_ced->cb0_name($cb0);
      printf(" %s", $name) if ( defined $name );
    }
    printf("\n");
  }
  if ( defined($opt_p) ) {
    # props
    my $props = $g_ced->ins_prop();
    if ( defined $props ) {
      printf("; Properties:\n");
      while( my($name, $pr) = each(%$props) ) {
        printf(" ; %s:", PR_name($name));
        # first - type, rest - list of fields names
        for ( my $fi = 0; $fi < scalar(@$pr); $fi++ ) {
          if ( !$fi ) {
            printf(" %s", PType_name($pr->[$fi]));
          } else { printf(" %s", $pr->[$fi]); }
        }
        printf("\n");
      }
    }
    # preds
    my $preds = $g_ced->ins_pred();
    if ( defined($preds) ) {
      printf("; Preds:\n");
      foreach my $pname ( sort keys %$preds ) {
        printf(" ; %s %s\n", $pname, $preds->{$pname});
      }
    }
  }
  1;
}

=pod

=head1 Registers reusing

I<reuse> attribute means hint for GPU scheduler that some register in an instruction can reuse the physical register
already allocated to one of its source operands, avoiding a full register allocation and reducing register pressure.
So having registers tracking (see L<https://redplait.blogspot.com/2025/11/barriers-registers-tracking-for-sass.html>)
it's easy to discover pattern for I<reuse> generated by ptxas:

=begin text

1a0: LOP3.LUT PT,R6,RZ,R15,RZ, 0x33,!PT ; R6 got some value
1d0: SHF.R.S32.HI R7,RZ, 0x1F,R6.reuse  ; R6 used as source operand and marked with reuse
1f0: IMAD.WIDE R6,PT,R4, 0x2,R6 ; and here it's actually reused as source operand
; Note that R6 also got new value: R6 (and R7 bcs of .WIDE) = R4 * 2 + R6

=end text

Track for R6 looks like

=begin text
;   1A0 mask 8000 <- INTEGER
;   1D0 mask 200 reuse INTEGER
;   1F0 mask 0 INTEGER
;   1F0 mask 8000 <- INTEGER

=end text

So we can build FSM to traverse registers track and try to find where we can insert I<reuse> attribute - when there are

=over

=item * two or more sequential reads

=item * not marked as reused by PTX yet

=item * instructions has no conditional @PX

=item * register is not wide

=item * and those instructions are located not very far from each other - bcs reuse cache size is unknown but obviously limited.
I arbitrary choosed value 0x70 - see constant MAX_REUSE_DIST

=back

unfortunately ragel (L<https://www.colm.net/open-source/ragel/>) can't produce perl code, so lets make FSM in old-school - manually

FSM is actually very simple and has only 3 states:

=over

=item 0 - no previous read operation, initial state

=item 1 - single read operation, store it somewhere

=item 2 - second read operation, add it to result after check distance and go to state 1

=back

=head3 Function prototype

Argument - array of register track - from RegTrack r/ur method, see how to dump it in function B<dump_gpr>

returs array of [ offset, mask ]

For described above example if I<reuse> attribute missed function should return

=begin text

 [0x1D0, 0x200]

=end text
=cut
sub collect_reuse
{
  my $rh = shift;
  return unless defined($rh);
  my @res;
  my $state = 0;
  my($prev);
  foreach my $l ( @$rh ) {
    # if this is write operation
    if ( $l->[2] ) { $state = 0; undef $prev; next; }
    # if this is wide
    my $wi = rh_widx($l->[1]);
    if ( $wi ) { $state = 0; undef $prev; next; }
    # if it has predicate
    if ( defined $l->[3] ) { $state = 0; undef $prev; next; }
    # we have some read operation - check if it's not first
    if ( $state && defined($prev)) {
      # check distance and that this is not Nth operand in the same instruction
      if ( $l->[0] != $prev->[0] && $l->[0] - $prev->[0] <= MAX_REUSE_DIST ) {
        if ( $gcdf->($prev->[0]) ) { # this address is not filtered?
          # check if previous read not marked already with reuse
          push(@res, $prev) unless ( rh_reuse($prev->[1]) );
        }
      }
    }
    # store current operation in $prev
    $state = 1;
    $prev = [ $l->[0], $l->[1] ];
  }
  # probably should add wantarray support
  return scalar(@res) ? \@res : undef;
}

sub disasm
{
  my $s_size = shift;
  my $sctx = make_sctx();
  do {
    my $off = $g_ced->get_off();
    check_sym($off);
    dump_ins($off, $sctx);
  } while( $g_ced->next_off() < $s_size && $g_ced->next() );
}

# latency reg tracking
# check if after swapping there is still enough latency
sub has_enough_lat
{
  my($ld, $pair) = @_;
  my $i1 = $pair->[0];
  my $i2 = $pair->[1];
  # find latency in ld->[5], key in instr->[0]
  unless ( exists $ld->[5]->{ $i1->[0] } ) {
    printf("; HEL cannot find latency for i1 %s at %X\n", $i1->[2], $i1->[0]);
    return 0;
  }
  my $il1 = $ld->[5]->{ $i1->[0] };
  unless ( exists $ld->[5]->{ $i2->[0] } ) {
    printf("; HEL cannot find latency for i2 %s at %X\n", $i2->[2], $i2->[0]);
    return 0;
  }
  my $il2 = $ld->[5]->{ $i2->[0] };
  # extract limits, if no - end of block at $ld->[0]
  my($i1_lim, $i2_lim);
  # end of block?
  my $i1_eob = 0;
  my $i2_eob = 0;
  # find limit for i1
  if ( defined $il1->[4] ) {
    $i1_lim = $il1->[4]->[0]->[0];
  } elsif ( defined $il1->[5] ) {
    $i1_lim = $il1->[5]->[0]->[0];
  } else {
    $i1_lim = $ld->[0];
    $i1_eob = 1;
  }
  # find limit for i2
  if ( defined $il2->[4] ) {
    $i2_lim = $il2->[4]->[0]->[0];
  } elsif ( defined $il2->[5] ) {
    $i2_lim = $il2->[5]->[0]->[0];
  } else {
    $i2_lim = $ld->[0];
    $i2_eob = 1;
  }
  # dump what we found
  if ( defined $opt_v ) {
    # i1
    printf("; HEL i1 %s at %X stall %X lim %X lat %d", $i1->[2], $i1->[0], $il1->[0], $i1_lim, $il1->[1]);
    printf($i1_eob ? " EOB\n": "\n");
    # i2
    printf("; HEL i2 %s at %X stall %X lim %X lat %d", $i2->[2], $i2->[0], $il2->[0], $i2_lim, $il2->[1]);
    printf($i2_eob ? " EOB\n": "\n");
  }
  # it's safe if both at End Of Block
  return 1 if ( $i1_eob && $i2_eob );
  # check if i1 has some gap
  if ( !$i1_eob ) {
    # check if we have some room, stall + lat < lim
    if ( $il1->[0] + $il1->[1] >= $i1_lim ) {
      printf("; HEL i1 %s at %X - no gap\n", $i1->[2], $i1->[0]);
      return 0;
    }
  }
  # check if i2 has some gap
  if ( !$i2_eob ) {
    # check if we have some room, stall + lat < lim
    if ( $il2->[0] + $il2->[1] >= $i2_lim ) {
      printf("; HEL i2 %s at %X - no gap\n", $i2->[2], $i2->[0]);
      return 0;
    }
  }
  return 1 if ( $i1_eob );
  # finally check than after swapping i1 will still fit in limit
  if ( $il2->[0] + $il1->[1] >= $i1_lim ) {
      printf("; HEL i1 at i2 %s at %X - no gap\n", $i1->[2], $i1->[0]);
      return 0;
    }
  1;
}

# for debugging dump 3rd element
sub dump_cl2
{
  my $cl = shift;
  if ( !defined($cl) ) {
   printf("undef\n");
  } elsif ( 'ARRAY' eq ref $cl ) {
   printf("diff %d\n", $cl->[0]);
  } else {
   printf("%d\n", $cl);
  }
}

# fill rl array for some interval
# args:
#  rl ref
#  start index
#  value
#  ftc from track_lat
#  il from block->[18]
sub fill_rl_interval
{
  my($rl, $start, $val, $ftc, $il) = @_;
  my $rl_len = scalar @$rl;
  my $res = 0;
  for my $i ( $start .. $rl_len - 1 ) {
    my $curr_i = $il->[$i];
    last if ( $curr_i->[0]->[0] >= $ftc->[0] );
    # check what we have
    unless( defined $rl->[$i] ) {
      $rl->[$i] = [ $val, $ftc ]; # put on index array [ value, ftc ]
      ++$res;
      next;
    }
    next if ( !$rl->[$i]->[0] ); # skip zeroes
    next if ( $rl->[$i]->[0] < $val );
    # update
    $rl->[$i] = [ $val, $ftc ];
    ++$res;
  }
  $res;
}

# like fill_rl but has end address
# args:
#  rl ref
#  start index
#  value
#  end address
#  ftc from track_lat
#  il from block->[18]
sub fill_rl_till
{
  my($rl, $start, $val, $end, $ftc, $il) = @_;
  my $rl_len = scalar @$rl;
  my $res = 0;
  for my $i ( $start .. $rl_len - 1 ) {
    my $curr_i = $il->[$i];
    last if ( $curr_i->[0]->[0] >= $ftc->[0] );
    last if ( $curr_i->[0]->[0] >= $end );
    # check what we have
    unless( defined $rl->[$i] ) {
      $rl->[$i] = [ $val, $ftc ]; # put on index array [ value, ftc ]
      ++$res;
      next;
    }
    next if ( !$rl->[$i]->[0] ); # skip zeroes
    next if ( $rl->[$i]->[0] < $val );
    # update
    $rl->[$i] = [ $val, $ftc ];
    ++$res;
  }
  $res;
}

# fill rl for swap probe for some interval
# args:
#  block (hold rl in [13] and remap in [14]
#  start idx
#  value
#  end address or undef
#  ftc from track_lat
sub refill_rl
{
  my($b, $start, $val, $end_addr, $ftc) = @_;
  my $rl = $b->[13];
  my $il = $b->[18];
  my $rl_len = scalar @$rl;
  my $res = 0;
  for my $i ( $start .. $rl_len - 1 ) {
    my $curr_i = $il->[$i];
    my $r_addr = remap_rl($b, $curr_i);
    last if ( $r_addr >= $ftc->[0] );
    last if ( defined($end_addr) && $r_addr >= $end_addr );
    # check what we have
    unless( defined $rl->[$i] ) {
      $rl->[$i] = [ $val, $ftc ]; # put on index array [ value, ftc ]
      ++$res;
      next;
    }
    next if ( !$rl->[$i]->[0] ); # skip zeroes
    next if ( $rl->[$i]->[0] < $val );
    # update
    $rl->[$i] = [ $val, $ftc ];
    ++$res;
  }
  $res;
}


# dec intervals from WaR
# args:
#  rl ref
#  start index
#  end address
#  dec value
#  ftc from track_lat
#  il from block->[18]
sub dec_rl_interval
{
  my($rl, $start, $end_addr, $dec, $ftc, $il) = @_;
  return 0 unless defined($start);
  my $rl_len = scalar @$rl;
  my $res = 0;
  for my $i ( $start .. $rl_len - 1 ) {
    my $curr_i = $il->[$i];
    last if ( $curr_i->[0]->[0] >= $end_addr );
    my $curr_rl = $rl->[$i];
    next unless defined($curr_rl);
    next if ( !$curr_rl->[0] );
    # ok, some rl with positive value
    ++$res;
    if ( $curr_rl->[0] < $dec ) {
      # just zero it
      $rl->[$i] = [ 0, $ftc ];
    } else {
      $rl->[$i] = [ $curr_rl->[0] - $dec, $ftc ];
    }
  }
  $res;
}

# dec_rl_interval for swap probes
# args:
#  block
#  start index
#  end address
#  dec value
#  ftc from track_lat
sub dec_swap_interval
{
  my($bl, $start, $end_addr, $dec, $ftc) = @_;
  return 0 unless defined($start);
  my $il = $bl->[18];
  my $rl = $bl->[13];
  my $rl_len = scalar @$rl;
  my $res = 0;
  for my $i ( $start .. $rl_len - 1 ) {
    my $curr_i = $il->[$i];
    last if ( remap_rl($bl, $curr_i) >= $end_addr );
    my $curr_rl = $rl->[$i];
    next unless defined($curr_rl);
    next if ( !$curr_rl->[0] );
    # ok, some rl with positive value
    ++$res;
    if ( $curr_rl->[0] < $dec ) {
      # just zero it
      $rl->[$i] = [ 0, $ftc ];
    } else {
      $rl->[$i] = [ $curr_rl->[0] - $dec, $ftc ];
    }
  }
  $res;
}


# dump rl for debugging
# args: rl, il from block->[18], header
sub dump_rl
{
  my($rl, $il, $hdr) = @_;
  my $latch = 0;
  my $rl_len = scalar @$rl;
  return unless $rl_len;
  for my $i ( 0 .. $rl_len - 1 ) {
    next unless( defined $rl->[$i] );
    unless($latch) {
      printf(";; RL %s:\n", $hdr);
      ++$latch;
    }
    printf("; off %X %d %s to %X\n", $il->[$i]->[0]->[0], $rl->[$i]->[0], $rl->[$i]->[1]->[2], $rl->[$i]->[1]->[0]);
  }
}

# dump rl slice from traverse_lat
# args: block index from, index to, header
sub dump_rl_slice
{
  my($b, $i_from, $i_to, $hdr) = @_;
  my $latch = 0;
  my $rl = $b->[13];
  my $rh = $b->[14];
  my $il = $b->[18];
  foreach my $i ( $i_from .. $i_to ) {
    next unless( defined $rl->[$i] );
    unless($latch) {
      printf(";; %s RL [%d..%d] %X - %X:\n", $hdr, $i_from, $i_to, remap_rl($b, $il->[$i_from]), remap_rl($b, $il->[$i_to]));
      ++$latch;
    }
    printf("; [%d] off %X", $i, remap_rl($b, $il->[$i]));
    my $addr = $il->[$i]->[0];
    printf("R") if exists($rh->{$addr});
    printf(" %d %s to %X\n", $rl->[$i]->[0], $rl->[$i]->[1]->[2], $rl->[$i]->[1]->[0]);
  }
}

# probably would be better to employ interval tree from https://github.com/redplait/dwarfdump/tree/main/perl/Interval-Tree
# but usually ranges is very limited amount so linear scan is ok here
# args: ranges array from gc_war/$gc_waw, offset
sub in_ranges
{
  my($ar, $off) = @_;
  return 0 unless defined($ar);
  foreach my $r ( @$ar ) {
    return 1 if ( $off >= $r->[0] && $off < $r->[1] );
  }
  0;
}

# extract old stall count for pair of adjacent instructions
# arg - item from block->[19] array
sub get_old_pair_stall
{
  my $b = shift;
  $b->[2]->[7]->[0] + $b->[3]->[7]->[0];
}

# block has 3 items used specificaly for collecting swap candidates during disasm - 13, 14, 15
# now we can reuse it at end of block to check if each pair satisfy scheduling constraints, so
# 13 - current RL array
# 14 - hash to remap swapped addresses. key - old address, value - new address
# args: block, address
sub remap($$)
{
  my($b, $adr) = @_;
  my $rh = $b->[14];
  return $rh->{$adr} if exists($rh->{$adr});
  $adr;
}

sub remap_rl($$)
{
  my($b, $rl) = @_;
  my $rh = $b->[14];
  my $addr = $rl->[0]->[0];
  return $rh->{$addr} if exists($rh->{$addr});
  $addr;
}

# remove WaRs from config/-e
# args: block, WaR hash
sub apply_war_config {
  my($bl, $war) = @_;
  return unless defined($war);
  my $efiltered = 0;
  if ( defined $bl->[20] ) {
      # apply -e, hash in aeh
      my $aeh = $bl->[20]->[0];
      my @del;
      foreach my $wk ( keys %$war ) {
        $ge_stat[4] += scalar @{ $war->{$wk} };
        if ( exists($aeh->{$wk}) ) {
          my $wra = $war->{$wk};
          my $old_wra = scalar @$wra;
          my $what = $aeh->{$wk};
          my @tmp = grep { $what != $_->[0]; } @$wra;
          my $new_wra = scalar @tmp;
printf("war %X what %X old %d new %d\n", $wk, $what, $old_wra, $new_wra) if defined($opt_d);
          if ( $old_wra > $new_wra ) {
            if ( $new_wra ) {
              $war->{$wk} = \@tmp;
            } else {
              push @del, $wk;
            }
            $ge_stat[2] += $old_wra - $new_wra;
            ++$efiltered;
          }
        }
      }
      delete $war->{$_} for @del;
  }
  if ( defined($gc_war) && scalar(@$gc_war) ) {
    my @del;
    foreach my $wk ( keys %$war ) {
      next unless in_ranges($gc_war, $wk);
       my $wra = $war->{$wk};
       # remove all items in config ranges
       my @tmp = grep { !in_ranges($gc_war, $_->[0]); } @$wra;
       if ( scalar @tmp ) {
         $war->{$wk} = \@tmp;
       } else {
         push @del, $wk;
         ++$efiltered;
       }
    }
    delete $war->{$_} for @del;
  }
  dump_war_hash($bl) if ( defined($opt_d) && $efiltered );
}

# You can have -s to swap pass - then it try to swap pairs of candidates in block->[19]
# or stall count optimization - then is just call process_lat
# So for each pass you can use different configs
# args: block, size of instructions array in block->[18]
sub traverse_lat
{
  my($bl, $lsize) = @_;
  my $waw = $bl->[12]->[0];
  # update stat
  $g_bl[0] += $lsize;
  $g_bl[1] += $bl->[16]->[0];
  # remove WaWs from config
  if ( defined $waw ) {
    my $efiltered = 0;
    if ( defined $bl->[20] ) {
      # apply -e, hash in aeh
      my $aeh = $bl->[20]->[0];
      my @del;
      foreach my $wk ( keys %$waw ) {
        $ge_stat[3] += scalar @{ $waw->{$wk} };
        if ( exists($aeh->{$wk}) ) {
          my $wra = $waw->{$wk};
          my $old_wra = scalar @$wra;
          my $what = $aeh->{$wk};
          my @tmp = grep { $what != $_->[0]; } @$wra;
          my $new_wra = scalar @tmp;
printf("wk %X what %X old %d new %d\n", $wk, $what, $old_wra, $new_wra) if defined($opt_d);
          if ( $old_wra > $new_wra ) {
            if ( $new_wra ) {
              $waw->{$wk} = \@tmp;
            } else {
              push @del, $wk;
            }
            $ge_stat[1] += $old_wra - $new_wra;
            ++$efiltered;
          }
        }
      }
      delete $waw->{$_} for @del;
    }
    if ( defined($gc_waw) && scalar(@$gc_waw) ) {
      my @del;
      foreach my $wk ( keys %$waw ) {
        next unless in_ranges($gc_waw, $wk);
        my $wra = $waw->{$wk};
        my @tmp = grep { !in_ranges($gc_waw, $_->[0]); } @$wra;
        if ( scalar @tmp ) {
          $waw->{$wk} = \@tmp;
        } else {
          push @del, $wk;
          ++$efiltered;
        }
      }
      delete $waw->{$_} for @del;
    }
    dump_waw_hash($bl) if ( defined($opt_d) && $efiltered );
  }
  unless( defined $opt_s ) {
    my $prof = prof(3);
    process_lat($bl, $lsize);
    $prof->() if defined $prof;
    return;
  }
  # check if we have swap candidtes list
  return unless ( defined $bl->[19] );
  my $prof = prof(4);
  if ( defined $waw ) {
    # filter out swap candidates where second item in WaW
    my @filt;
    foreach my $sc ( @{ $bl->[19] } ) {
       my $second_addr = $sc->[3]->[0];
       next if exists $waw->{$second_addr};
       push @filt, $sc;
    }
    return unless ( scalar @filt );
    $bl->[19] = \@filt;
  }
  # setup
  my $il = $bl->[18]; # pairs of [ instr, lat ]
  {
    my %rh;
    $bl->[14] = \%rh;
  }
  my $war = $bl->[12]->[1];
  apply_war_config($bl, $war);
  # hash to fast retrive indices - key is address, value is index
  # Warning - it's never patched while swap instruction, so ins->[0] can mismatch the key
  my %ids;
  for my $i ( 0 .. $lsize - 1 ) {
    my $iaddr = $il->[$i]->[0]->[0];
    $ids{$iaddr} = $i;
  }
  # fill control joints array - copy&paste from process_lat, bad taste, yeah, I know
  my @cj;
  for my $i ( 0 .. $lsize - 1 ) {
    my $ins = $il->[$i]->[0];
    if ( $ins->[5] || $ins->[21] ) {
      push @cj, [ $ins->[0], $i ];
    }
  }
  my $cj_size = scalar @cj;
  my $lrt = $bl->[11];
  # data for rollback
  my $rollback = 1;
  my($first_idx, $first_adr, $second_adr, $last_idx, $left_roll, $right_roll, $last_succ);
  # enum all candidates and try to apply RaWs & WaRs to see if both instrunctions fit in limits
  # bcs it's too expensive to apply all - fill RL only in range first - MAX_SWAP_DIST .. second + MAX_SWAP_DIST
  foreach my $sc ( @{ $bl->[19] } ) {
    # setup addresses/indices
    $first_adr = $sc->[2]->[0];
    $second_adr = $sc->[3]->[0];
    # if previous pair was successfully swapped - skip current if it overlaps with previous
    next if ( defined($last_succ) && $last_succ == $first_adr );
    next unless exists($ids{$first_adr}); # wtf? Here nothing has been patched yet so it's safe to just go to next loop
    $first_idx = $ids{$first_adr};
    # find left index/address of range
    my $left = $first_adr;
    for ( my $i = $first_idx; $i >= 0; --$i ) {
      my $iaddr = remap_rl($bl, $il->[$i]);
      last if ( $iaddr + MAX_SWAP_DIST < $first_adr );
      $left = $iaddr;
    }
    my $left_idx = $ids{$left};
    # find starting index in cj
    my $cj_idx = 0;
    for my $i ( 0 .. $cj_size - 1 ) {
      last if ( $cj[$i]->[0] >= $left );
      $cj_idx++;
    }
    # find right index/address of range
    my $right = $second_adr;
    $last_idx = $first_idx + 1;
    for my $i ( $first_idx + 1 .. $lsize - 1 ) {
      my $iaddr = remap_rl($bl, $il->[$i]);
      last if ( $iaddr > $second_adr + MAX_SWAP_DIST );
      $right = $iaddr;
      $last_idx = $i;
    }
    # dump found stuff for debugging
    printf("cand %X - %X: idx %d cj_idx %d/%d left %X right %X\n", $first_adr, $second_adr,
      $first_idx, $cj_idx, $cj_size, $left, $right) if ( defined $opt_d );
    if ( $last_idx - $left_idx < MIN_SWAP_WINDOW ) {
      printf("too narrow window (%d), skip\n", $last_idx - $left_idx) if ( defined $opt_d );
      ++$gs_too_narrow;
      next; # it's safe bcs we still patch nothing here
    }
    # swap instructions and stall counts in it - from here we must have rollback is case of errors/failure
    # save old rolled stall counts in left_roll/right_roll
    # WARNING - from here you can't just next, use goto ROLLB
    $left_roll = $il->[$first_idx]->[1]->[0];
    $right_roll = $il->[$first_idx + 1]->[1]->[0];
    # swap items
    my $tmp_swap = $il->[$first_idx];
    $il->[$first_idx] = $il->[$first_idx + 1];
    $il->[$first_idx + 1] = $tmp_swap;
    # fix rolled stall counts
    $il->[$first_idx]->[1]->[0] = $left_roll;
    $il->[$first_idx + 1]->[1]->[0] = $left_roll + $il->[$first_idx]->[1]->[3];
    # fix remap hash
    $bl->[14]->{$first_adr} = $second_adr;
    $bl->[14]->{$second_adr} = $first_adr;
    # make new rl
    my @rl = ( undef ) x $lsize;
    $bl->[13] = \@rl;
    my $curry_dump = sub {
      my $hdr = shift;
      dump_rl_slice($bl, $left_idx, $last_idx, $hdr) if defined($opt_d);
    };
    # fill RL - logic almost like in process_lat
   for my $i ( $left_idx .. $last_idx ) {
      my $orig_addr = $il->[$i]->[0]->[0];
      my $raddr = remap_rl($bl, $il->[$i]);
printf("fill_rl orig %X raddr %X i %d, cj %d/%d\n", $orig_addr, $raddr, $i, $cj_idx, $cj_size) if defined($opt_d);
      ++$cj_idx if ( $cj_size && $cj_idx < $cj_size && $raddr == $cj[$cj_idx]->[0] );
     next unless( exists $lrt->{$orig_addr} );
      my $lar = $lrt->{$orig_addr};
      my $lar_size = scalar(@$lar);
      my $lar_idx = 0;
      my $start_lat = $il->[$i]->[1]->[0];
      my $must_be = $lar->[$lar_idx]->[1];
printf("must_be %d start_lat %d\n", $must_be, $start_lat) if defined($opt_d);
      for my $j ( $i + 1 .. $last_idx ) {
        my $in_cj = 0;
        $in_cj = (remap_rl($bl, $il->[$j]) == $cj[$cj_idx]->[0] ) if ( $cj_size && $cj_idx < $cj_size );
        next if (!$in_cj && $lar->[$lar_idx]->[0] != remap_rl($bl, $il->[$j]) );
        if ( $start_lat + $must_be > $il->[$j]->[1]->[0] ) {
 printf("%X start %d must_be %d fact %d off %X j %d\n",
   $raddr, $start_lat, $must_be, $il->[$j]->[1]->[0], $lar->[$lar_idx]->[0], $j) if defined($opt_d);
          goto ROLLB;
        } elsif ( $start_lat + $must_be == $il->[$j]->[1]->[0] ) {
          refill_rl($bl, $i, 0, $in_cj ? $cj[$cj_idx]->[0] : $right, $lar->[$lar_idx]);
        } else {
          refill_rl($bl, $i, $il->[$j]->[1]->[0] - ($start_lat + $must_be),
            $in_cj ? $cj[$cj_idx]->[0] : $right,
            $lar->[$lar_idx]
          );
        }
        last if ( ++$lar_idx >= $lar_size );
        $start_lat = $il->[$j]->[1]->[0];
        $must_be = $lar->[$lar_idx]->[1];
      }
    }
    $curry_dump->('initial');
    # now apply WaRs in range $left .. $right, indices map in ids
    unless( defined $opt_w ) {
      foreach my $wark ( sort { $a <=> $b } keys %$war ) {
        my $wara = $war->{$wark};
        # wark - offset where write happens, wara - array of sources
        next if ( $wark < $left );
        my $app_cnt = 0;
        foreach my $src ( @$wara ) {
          next if ( $wark == $src->[0] ); # self-reference
          my $w_addr = remap($bl, $src->[0]);
          next if ( $w_addr < $left || $w_addr > $right );
          my $war_idx = $ids{$w_addr}; # index in rl
          unless ( defined $war_idx ) {
            croak("cant find war idx $w_addr in $wark");
            next;
          }
 printf("apply WaR from %X (%d) till %X, v %d\n", $w_addr, $war_idx, $wark, $src->[1]) if defined($opt_d);
          dec_swap_interval($bl, $war_idx, remap($bl, $wark), $src->[1], $src);
          ++$app_cnt;
        }
        last if ( $wark > $right && !$app_cnt ); # they sorted by addresses so this is safe optimization
      }
      $curry_dump->('after WaRs');
    }
    # mark WaWs as undef
    if ( defined $waw ) {
      my $applied = 0;
      for my $i ( $left_idx .. $last_idx ) {
        my $orig_addr = $il->[$i]->[0]->[0];
        next unless(exists $waw->{$orig_addr});
        # check if this WaW cover our pair
        goto ROLLB if ( $orig_addr == $first_adr || $orig_addr == $second_adr );
        $rl[$i] = undef;
        ++$applied;
      }
      $curry_dump->('after WaWs') if $applied;
    }
    # final check
    goto ROLLB if ( defined($rl[$first_idx]) && $rl[$first_idx]->[0] <= 0 );
    goto ROLLB if ( defined($rl[$first_idx+1]) && $rl[$first_idx+1]->[0] <= 0 );
    $sc->[1] = $rl[$first_idx]->[0] if ( defined($rl[$first_idx]) && $sc->[1] > $rl[$first_idx]->[0] );
    goto ROLLB unless $sc->[1];
    # ok, we really can swap this pair
    $rollback = 0;
    $last_succ = $second_adr;
    # update stat
    upd_swap_stat($sc->[1], get_old_pair_stall($sc));
    add_real_swap($sc->[2], $sc->[3]) if defined($opt_S);
    if ( defined $opt_P ) {
      my @swap_item = ( $sc->[2], $sc->[3], $sc->[1] );
      unless( defined $bl->[15] ) {
        $bl->[15] = [ \@swap_item ];
      } else {
        push @{ $bl->[15] }, \@swap_item;
      }
    }
ROLLB:
    if ( $rollback ) {
      # unswap items
      my $tmp_swap = $il->[$first_idx];
      $il->[$first_idx] = $il->[$first_idx + 1];
      $il->[$first_idx + 1] = $tmp_swap;
      # set original rolled stall counts
      $il->[$first_idx]->[1]->[0] = $left_roll;
      $il->[$first_idx + 1]->[1]->[0] = $right_roll;
      # remove remaps
      delete $bl->[14]->{$first_adr};
      delete $bl->[14]->{$second_adr};
    }
  }
  $prof->() if defined $prof;
}

# args: block, size of instructions array in block->[18]
sub process_lat
{
  my($bl, $lsize) = @_;
  my $ld = $bl->[16]; # latency data
  my $il = $bl->[18]; # pairs of [ instr, lat ]
  # call/ret/indirect branches are joints
  # - for themself
  # - for all preceeding instructions
  # so lets collect them first into @cj as [ address, index ]
  # bcs we process by offsets @cj also already ordered by instruction offsets too
  # it means that for iteration we can use single index $cj_idx
  my @cj;
  # for -R option this is set of relaxed instructions addresses
  my %in_R;
  for my $i ( 0 .. $lsize - 1 ) {
    my $ins = $il->[$i]->[0];
    if ( $ins->[5] || $ins->[21] ) {
printf("cj %X %d\n", $ins->[0], $ins->[5]) if ( defined $opt_d );
      push @cj, [ $ins->[0], $i ];
    }
  }
  # data for cj tracking
  my $cj_size = scalar @cj;
  my $cj_idx = 0;
  # lets build array of redundant stall counts
  # undef means no value yet, else [ latency diff (0 - can't reduce latency), what for debugging ]
  my @rl = ( undef ) x $lsize;
  my $lrt = $bl->[11];
  for my $i ( 0 .. $lsize - 1 ) {
    my $caddr = $il->[$i]->[0]->[0];
    ++$cj_idx if ( $cj_size && $cj_idx < $cj_size && $caddr == $cj[$cj_idx]->[0] );
    next unless( exists $lrt->{$caddr} );
    # array from track_latency - is inherently already sorted by joints addresses
    my $lar = $lrt->{$caddr};
    my $lar_size = scalar(@$lar);
    my $lar_idx = 0;
    my $start_lat = $il->[$i]->[1]->[0];
    my $must_be = $lar->[$lar_idx]->[1];
    if ( defined($opt_R) && $il->[$i]->[0]->[19]) {
      my $relaxed = $il->[$i]->[0]->[19];
      my $il_stall = lat_stall($il->[$i]);
      if ( $relaxed < $must_be && $il_stall > 1 ) {
 printf("apply -R for %X, relaxed %d must_be %d, stall %d\n", $il->[$i]->[0]->[0], $relaxed, $must_be, $il_stall) if defined($opt_d);
        $must_be = $relaxed;
        $in_R{$caddr} = 1;
      }
    }
    my $cj_breaked = 0;
    for my $j ( $i + 1 .. $lsize - 1 ) {
      my $in_cj = 0;
      $in_cj = ($il->[$j]->[0]->[0] == $cj[$cj_idx]->[0] ) if ( $cj_size && $cj_idx < $cj_size );
printf("in_cj %X for %X\n", $il->[$j]->[0]->[0], $caddr) if ( $in_cj && defined($opt_d) );
      next if (!$in_cj && $lar->[$lar_idx]->[0] != $il->[$j]->[0]->[0] );
# printf("%X start %d must_be %d fact %d off %X\n", $caddr, $start_lat, $must_be, $il->[$j]->[1]->[0], $lar->[$lar_idx]->[0]);
      if ( $start_lat + $must_be >= $il->[$j]->[1]->[0] ) {
        fill_rl_interval(\@rl, $i, 0, $lar->[$lar_idx], $il);
      } else {
        if ( $in_cj ) {
          ++$g_bl[6] if ( !$cj_breaked++ );
          fill_rl_till(\@rl, $i, $il->[$j]->[1]->[0] - ($start_lat + $must_be), $cj[$cj_idx]->[0], $lar->[$lar_idx], $il);
        } else {
          fill_rl_interval(\@rl, $i, $il->[$j]->[1]->[0] - ($start_lat + $must_be), $lar->[$lar_idx], $il);
        }
      }
      last if ( ++$lar_idx >= $lar_size );
      $start_lat = $il->[$j]->[1]->[0];
      $must_be = $lar->[$lar_idx]->[1];
    }
  }
  dump_rl(\@rl, $il, 'initial') if defined($opt_d);
  my $waw = $bl->[12]->[0];
  # move cj into WaW hash $block->[12]->[0]
  foreach my $cji ( @cj ) {
    next if exists $waw->{$cji->[0]};
    $waw->{$cji->[0]} = 'CJ';
  }
  undef @cj;
  # appy WaR
  unless( defined $opt_w ) {
    # map offset -> index
    my %oi;
    $oi{ $il->[$_]->[0]->[0] } = $_ for ( 0 .. $lsize - 1 );
    my $war = $bl->[12]->[1];
    apply_war_config($bl, $war);
    my $war_patches = 0;
    foreach my $wark ( sort { $a <=> $b } keys %$war ) {
      my $wara = $war->{$wark};
      # wark - offset where write happens, wara - array of sources
      foreach my $src ( @$wara ) {
        if ( $wark == $src->[0] ) { # self-reference - put it in waw with tag Swar
          $waw->{$wark} = 'Swar' unless exists ( $waw->{$wark} );
        } else {
          my $w_addr = $src->[0];
          my $war_idx = $oi{$w_addr}; # index in rl
          unless ( defined $war_idx ) {
            croak("cant find war idx $w_addr in $wark");
            next;
          }
 printf("apply WaR from %X (%d) till %X, v %d\n", $src->[0], $war_idx, $wark, $src->[1]) if defined($opt_d);
          $war_patches += dec_rl_interval(\@rl, $war_idx, $wark, $src->[1], $src, $il);
        }
      }
    }
    dump_rl(\@rl, $il, 'after WaR') if ( defined($opt_d) && $war_patches );
  }
  if ( defined $opt_R ) {
    $g_R[1] += scalar keys %in_R;
  }
  # traverse rl and collect instructions to patch stall in @patch_list [ $idx, $stall_diff ]
  my @patch_list;
  # visited - key is rl item, value [ rl_item, lat_limit ]
  my(%visited, $rl_item, $lat_lim);
  for my $i ( 0 .. $lsize - 1 ) {
     # skip empty
    if ( !defined($rl[$i]) || !$rl[$i]->[0] ) {
       $rl_item = undef;
       next;
    }
    my $caddr = $il->[$i]->[0]->[0];
    # check if this is the same range
    if ( !defined $rl_item ) {
      $rl_item = $rl[$i];
      if ( exists $visited{ $rl_item } ) {
        $lat_lim = $visited{ $rl_item }->[1];
      } else {
        $lat_lim = $rl_item->[0];
        $visited{ $rl_item } = [ $rl_item, $rl_item->[0] ];
      }
    } elsif ( $rl_item != $rl[$i] ) { # new range
      $rl_item = $rl[$i];
      if ( exists $visited{ $rl_item } ) {
        $lat_lim = $visited{ $rl_item }->[1];
      } else {
        $lat_lim = $rl_item->[0];
        $visited{ $rl_item } = [ $rl_item, $rl_item->[0] ];
      }
    }
    next unless($lat_lim);
    # check instruction in WaW/CJ
    next if ( exists $waw->{$caddr} );
    unless(defined $opt_a) {
      # skip cf
      next if ( is_cf($il->[$i]->[0], $opt_v) );
      # skip brt
      next if ( $il->[$i]->[0]->[5] );
      # skip bssy
      next if ( $il->[$i]->[0]->[9] );
      # check if this instruction has wait index - then latency is unpredictable
      next if ( defined $il->[$i]->[0]->[17] );
    }
    # skip dual
    next if ( $il->[$i]->[0]->[8] );
    # update count of instrs with range
    $g_bl[5]++;
    my $st = lat_stall($il->[$i]);
    next if ( $st <= 2 );
    # min wait
    if ( defined($opt_m) && defined($il->[$i]->[0]->[11]) ) {
      next if ( $st <= $il->[$i]->[0]->[11] );
    }
    # check if scbd is SINK
    next if ( defined($il->[$i]->[15]) && 3 == $il->[$i]->[15] );
    # apply config
    next unless( $gcdf->($il->[$i]->[0]) );
    # ok, probably can patch - check limits
    my $curr_dec;
    if ( defined $il->[$i]->[0]->[11] ) {
      $curr_dec = $st - $il->[$i]->[0]->[11];
    } else {
      $curr_dec = $st - GAIN_LIMIT;
    }
    next if ( $curr_dec < 0 );
    $curr_dec = limit_stall($curr_dec, $st);
    next unless($curr_dec);
    $curr_dec = $lat_lim if ( $curr_dec > $lat_lim );
    $g_bl[3] += $curr_dec;
    $g_bl[4]++;
    $lat_lim -= $curr_dec;
    $visited{ $rl_item }->[1] -= $curr_dec;
    printf("; can dec %d-%d at %X lat_lim %d %s\n", lat_stall($il->[$i]), $curr_dec, $il->[$i]->[0]->[0], $lat_lim, $il->[$i]->[0]->[2]) if defined($opt_d);
    push @patch_list, [ $il->[$i], $curr_dec ] if ( defined $opt_P );
    if ( defined $opt_R ) {
      ++$g_R[2] if ( exists $in_R{ $il->[$i]->[0]->[0] } );
    }
    add_reduced($il->[$i]->[0]) if defined($opt_S);
  }
  # check if this block had bad latency
  $g_bl[2]++ if ( $ld->[2] );
  if ( defined $opt_P ) { # patch if we need to
    foreach my $pair ( @patch_list ) {
      dec_stall($pair->[0], $pair->[1]);
    }
  }
}

# args: current item [instr, latency data], diff
sub dec_stall
{
  my($ci, $adiff) = @_;
  return 0 if ( $adiff < 0 );
  my $off = $ci->[0]->[0];
  unless ( $g_ced->off( $off ) ) {
    carp("traverse_lat: off($off) failed");
    $gsp_bad++;
    return 0;
  }
  # calc stall diff
  my $c_stall = $ci->[0]->[7]->[0];
printf("%X adiff %d cstall %d\n", $ci->[0]->[0], $adiff, $c_stall) if defined($opt_d);
  my $diff = limit_stall($adiff, $c_stall);
  return 0 unless $diff;
printf("%X tdiff %d cstall %d\n", $ci->[0]->[0], $diff, $c_stall) if defined($opt_d);
  # patch
  my $patched = $ci->[0]->[7]->[1] - $diff;
  unless ( $g_ced->patch(USCHED, $patched) ) {
    printf("traverse_lat: patch stall(%X) failed, dec_stall %d, patched %d\n", $off, $diff, $patched);
    $gsp_bad++;
    return 0;
  }
  printf("; dec_stall %X %s dec %d usched %d\n", $off, $ci->[0]->[2], $diff, $patched) if defined($opt_v);
  $gsp_patched++;
  # update stat
  $g_bl[7]++;
  $g_bl[8] += $diff;
  1;
}

# filter pair of candidates for swapping by latency
# arg: block
# return if swap list is not empty
sub check_swap_lat
{
  my $bl = shift;
  my $ld = $bl->[16];
  my @res;
  foreach my $pair ( @{ $bl->[15] } ) {
    next if ( !has_enough_lat($ld, $pair) );
    push @res, $pair;
  }
  $bl->[15] = \@res;
  return 0 != scalar @res;
}

# apply snap
# args: latency data from block->[16], track snapshot
sub track2lat
{
  my $res = 0;
  my($ld, $g, $pr) = @_;
  # registers
  if ( defined $g ) {
    # 1) check reading
    while( my($r, $flag) = each(%$g) ) {
      next if ( $flag == 0x80 ); # skip write ops
      if ( exists $ld->[6]->{$r} ) {
        my $pl = $ld->[6]->{$r};
        # bcs we processing instruction in ascending order of their addresses
        # we should mark instruction only if it not marked yet
        $pl->[4] = [ $ld->[4], $r ] if ( !defined($pl->[4]) && !defined($pl->[5]) );
      }
    }
    # 2) update writes to current instruction in ld->[4]
    while( my($r, $flag) = each(%$g) ) {
      next unless( $flag & 0x80 ); # skip non-write ops
      $ld->[6]->{$r} = $ld->[4];   # ld->[4] is currently processing instruction, 6 - map for registers
      $res++;
    }
  }
  # predicates
  if ( defined $pr ) {
    # 3) check predicates reading
    while( my($r, $flag) = each(%$pr) ) {
      next if ( $flag == 2 ); # skip write ops
      if ( exists $ld->[7]->{$r} ) {
        my $pl = $ld->[7]->{$r};
        # bcs we processing instruction in ascending order of their addresses
        # we should mark instruction only if it not marked yet
        $pl->[5] = [ $ld->[4], $r ] if ( !defined($pl->[4]) && !defined($pl->[5]) );
      }
    }
    # 4) update predicates updating to current instruction in ld->[4]
    while( my($r, $flag) = each(%$pr) ) {
      next unless ( $flag & 2 ); # skip non-write ops
      $ld->[7]->{$r} = $ld->[4]; # ld->[4] is currently processing instruction, 7 - map for predicates
      $res++;
    }
  }
  $res;
}

sub dump_who
{
  my $who = shift;
  if ( defined $who->[4] ) {
    printf(" by reg at %X", $who->[4]->[0]->[2]);
  } elsif ( defined $who->[5] ) {
    printf(" by pred at %X", $who->[5]->[0]->[2]);
  }
  printf("\n");
}

# dump latency xrefs - for debugging mostly
# arg: latency data from block->[16]
sub dump_t2l
{
  my $ld = shift;
  if ( defined($ld->[6]) && keys %{$ld->[6]} ) {
    printf("; t2l registers:\n");
    while( my($r, $who) = each(%{$ld->[6]}) ) {
      next unless defined($who);
      if ( defined $who->[1] ) {
        printf(";  %sR%d: at %X lat %d", $r & UR ? 'U' : '', $r & 0xff, $who->[2], $who->[1]);
      } else {
        printf(";  %sR%d: at %X UNK lat", $r & UR ? 'U' : '', $r & 0xff, $who->[2]);
      }
      dump_who($who);
    }
  }
  if ( defined($ld->[7]) && keys %{$ld->[7]} ) {
    printf("; t2l predicates:\n");
    while( my($r, $who) = each(%{$ld->[7]}) ) {
      next unless defined($who);
      if ( defined $who->[1] ) {
        printf(";  %sP%d at %X lat %d", $r & UR ? 'U' : '', $r & 0x7, $who->[2], $who->[1]);
      } else {
        printf(";  %sP%d at %X UNK lat", $r & UR ? 'U' : '', $r & 0x7, $who->[2]);
      }
      dump_who($who);
    }
  }
}

# -T machinery - it can't be placed inside block bcs must keep data while processing set of blocks
# so it is global hash, key is reg from snap, value is [ number of blocks, block start addr ]
# must be reset at end of section processing
my %g_Tr;
# and the same for score boards
my %g_Tbd;
# two ref to map where key is reg idx and value is [ always_zero, cumulative history len] - for registers always used with zero windex
my($g_Trw0, $g_Turw0);

# add zero-windex registers from reg track at end of some block
# args: prev rw0, rt, ref to hash from (u)rs_nw
sub merge_rw0
{
  my($prev, $rt, $hr) = @_;
  return $prev unless(defined $hr);
  my %tmp;
  my $add = sub {
   my $r = shift;
   if ( $hr->{$r} ) {
     $tmp{$r} = [ 1, $r & UR ? $rt->ur_len($r & 0xff) : $rt->r_len($r) ];
   } else {
     $tmp{$r} = [ 0, 0 ];
   }
  };
  unless( defined $prev ) { # this is first call
    return \%tmp unless( defined $hr );
    $add->($_) for ( keys %$hr );
    return \%tmp;
  }
  return $prev unless( defined $hr );
  foreach my $r ( keys %$hr ) {
    if ( exists $prev->{$r} ) {
      # check if both old and new marked with 1
      if ( $prev->{$r}->[0] && $hr->{$r} ) {
        $tmp{$r} = [ 1, $prev->{$r}->[1] + ($r & UR) ? $rt->ur_len($r & 0xff) : $rt->r_len($r) ];
      } else {
        $tmp{$r} = [ 0, 0 ];
      }
    } else { # new reg
     $add->($r);
    }
  }
  # finally copy all values from old map not presented in current rt
  # if you remove this loop you will get only registers used in every block
  for ( keys %$prev ) {
    $tmp{$_} = $prev->{$_} unless( exists $hr->{$)} );
  }
  return \%tmp;
}

# add zero-windex regs from rt
# arg: rt
sub add_rw0
{
  my $rt = shift;
  $g_Trw0 = merge_rw0($g_Trw0, $rt, $rt->rs_nw());
  $g_Turw0 = merge_rw0($g_Turw0, $rt, $rt->urs_nw());
}

# dump zero-windex regs
# arg: ref to rw0 hash, is uniform
sub dump_rw0
{
  my($hr, $uni) = @_;
  return unless defined($hr);
  return unless( scalar keys %$hr );
  my @rw0 = sort { $a <=> $b } grep { $hr->{$_}->[0] } keys %$hr;
  printf(";;; 0Windex %sRegs %d:\n", $uni ? 'U' : '', scalar @rw0);
  foreach my $r ( @rw0 ) {
    printf(";  %sR%d - %d\n", $uni ? 'U' : '', $r & 0xff, $hr->{$r}->[1]);
  }
}

# args: g from snap, block
sub snap2T
{
  my($g, $bl) = @_;
  return unless defined($g);
  foreach my $r ( keys %$g ) {
    if ( exists $g_Tr{$r} ) {
      my $ar = $g_Tr{$r};
      next if ( $ar->[0] > 1 );
      next if ( $ar->[1] == $bl->[0] );
      $ar->[0]++;
    } else {
      $g_Tr{$r} = [ 1, $bl->[0] ];
    }
  }
}

# args: snap_bd, block
sub snap_bd2T
{
  my($g, $bl) = @_;
  return unless defined($g);
  foreach my $r ( keys %$g ) {
    if ( exists $g_Tbd{$r} ) {
      my $ar = $g_Tbd{$r};
      next if ( $ar->[0] > 1 );
      next if ( $ar->[1] == $bl->[0] );
      $ar->[0]++;
    } else {
      $g_Tbd{$r} = [ 1, $bl->[0] ];
    }
  }
}

sub reseT {
 %g_Tr = (); %g_Tbd = ();
 undef $g_Trw0;
 undef $g_Turw0
}

# args - list of blocks
sub dump_T
{
  my $bl = shift;
  my $bl_size = scalar @$bl;
  my $latch = 0;
  my %b_hash; # key - block start, value - whole block
  my $m_r = 0;
  my $m_ur = 0;
  while( my($r, $ar) = each(%g_Tr) ) {
    my $r_idx = $r & 0xff;
    if ( $r & UR ) {
      next if ( defined($g_urz) && $r_idx >= $g_urz );
      $m_ur = $r_idx if ( $r_idx > $m_ur );
    } else {
      $m_r = $r_idx if ( $r_idx > $m_r );
    }
    next if ( $ar->[0] != 1 );
    if ( !$latch++ ) {
      printf(";;; Registers used in single block:\n");
      $b_hash{ $_->[0] } = $_ for @$bl;
    }
    # store to g_sbrT
    if ( $r & UR ) { $g_sbrT[1]++; }
    else { $g_sbrT[0]++; }
    printf(";  %sR%d in %X", $r & UR ? 'U' : '', $r_idx, $ar->[1]);
    if ( exists $b_hash{ $ar->[1] } ) {
      my $fb = $b_hash{ $ar->[1] };
      printf(" end %X%s", $fb->[1]->[1], get_block_type($fb));
    }
    printf("\n");
  }
  # dump score boards used in single block
  # reuse b_hash from prev loop - it was inited if we have non-zero $latch
  my $m_bd = 0;
  my $b_filled = $latch;
  $latch = 0;
  while( my($r, $ar) = each(%g_Tbd) ) {
    $m_bd = $r if ( $r > $m_bd );
    next if ( $ar->[0] != 1 );
    printf(";;; BDs used in single block:\n") if ( !$latch++ );
    unless( $b_filled ) {
      $b_hash{ $_->[0] } = $_ for @$bl;
      ++$b_filled;
    }
    printf(";  B%d in %X", $r, $ar->[1]);
    if ( exists $b_hash{ $ar->[1] } ) {
      my $fb = $b_hash{ $ar->[1] };
      printf(" end %X%s", $fb->[1]->[1], get_block_type($fb));
    }
    printf("\n");
  }
  # check holes in regular registers
  my %rholes;
  my $rh_cnt = 0;
  if ( $m_r ) {
    $g_rpT[0] += $m_r;
    $latch = 0;
    for my $i ( 0 .. $m_r ) {
      next if ( exists $g_Tr{$i} );
      printf("; RHoles max %d:", $m_r) if ( !$latch++ );
      printf(" R%d", $i);
      $rholes{$i}++;
      $rh_cnt++;
      $g_rpT[2]++;
    }
    printf("\n") if $latch;
  }
  $g_rpT[4]++ if ( $rh_cnt );
  # check holes in uniform registers
  if ( $m_ur ) {
    $g_rpT[1] += $m_ur;
    $latch = 0;
    for my $i ( 0 .. $m_ur ) {
      next if ( exists $g_Tr{$i | UR} );
      printf("; URHoles max %d:", $m_ur) if ( !$latch++ );
      printf(" UR%d", $i);
      # skip holes up to UR3
      $g_rpT[3]++ if ( $i > 3 );
    }
    printf("\n") if $latch;
  }
  # check holes in score boards
  if ( $m_bd ) {
    $latch = 0;
    for my $i ( 0 .. $m_bd ) {
      next if ( exists $g_Tbd{$i} );
      printf("; BDHoles max %d:", $m_bd) if ( !$latch++ );
      printf(" B%d", $i);
    }
    printf("\n") if $latch;
  }
  # dump (u)rw0
  if ( defined $g_Trw0 ) {
    if ( $rh_cnt ) {
      my $red_res = try_est_rholes($g_Trw0, $m_r, $rh_cnt, \%rholes);
      $g_rpT[6]++ if ( 2 == $red_res );
      $g_rpT[7]++ if ( 1 == $red_res );
    }
    dump_rw0($g_Trw0, 0);
  }
  dump_rw0($g_Turw0, 1) if ( defined $g_Turw0 );
  if ( $bl_size ) {
    printf("; %d regs, avg %f per block\n", $g_rsT[5], 1.0 * $g_rsT[5] / $bl_size ) if $g_rsT[5];
    printf("; %d uregs, avg %f per block\n", $g_rsT[6], 1.0 * $g_rsT[6] / $bl_size ) if $g_rsT[6];
    printf("; %d preds, avg %f per block\n", $g_rsT[7], 1.0 * $g_rsT[7] / $bl_size ) if $g_rsT[7];
    printf("; %d upreds, avg %f per block\n", $g_rsT[8], 1.0 * $g_rsT[8] / $bl_size ) if $g_rsT[8];
    printf("; %d BD, avg %f per block\n", $g_rsT[9], 1.0 * $g_rsT[9] / $bl_size ) if $g_rsT[9];
    printf("; %d yields, avg %f per block\n", $g_ystat[0], 1.0 * $g_ystat[0] / $bl_size ) if $g_ystat[0];
    printf(";  %d yields without wait, avg %f per block\n", $g_ystat[2], 1.0 * $g_ystat[2] / $bl_size ) if $g_ystat[2];
    printf(";  %d wait without yields, avg %f per block\n", $g_ystat[3], 1.0 * $g_ystat[3] / $bl_size ) if $g_ystat[3];
    printf("; %d single block registers (%f from total)\n", $g_sbrT[0], 1.0 * $g_sbrT[0] / $g_rsT[5]) if ( $g_rsT[5] && $g_sbrT[0] );
    printf("; %d single block uregisters (%f from total)\n", $g_sbrT[1], 1.0 * $g_sbrT[1] / $g_rsT[6]) if ( $g_rsT[6] && $g_sbrT[1] );
  }
  next_srT();
}

# args: g_Trw0 hash ref, max regs, holes count, hash of holes
# return 2 if we can reduce whole holes set
# 1 if we can reduce only some last
# 0 if we can't reduce anything
sub try_est_rholes
{
  my($rw0, $mr, $hc, $holes) = @_;
  my $res = 0;
  if ( $g_currsym != $g_start_sym ) {
    printf("VERDICT: no bcs currsym %s and start %s\n", $g_currsym->[0], $g_start_sym->[0]);
    return 0;
  }
  # check hc from mr backward
  for ( my $i = 0; $i < $mr; $i++ ) {
    my $r = $mr - $i;
    last if ( $r == 1 ); # skip R1 - used for stack
    next if ( exists $holes->{$r} ); # skip registers already in holes
    if ( exists($rw0->{$r}) && $rw0->{$r}->[0] ) {
      last if ( ++$res == $hc );
      next;
    }
    last;
  }
  printf("VERDICT: %d from %d\n", $res, $hc);
  return 0 unless($res);
  $g_rpT[5] += $res;
  return 2 if ( $res == $hc );
  1;
}

# dump reg track snapshot for current instruction
sub dump_snap
{
  my($g, $pr) = @_;
  if ( defined $g ) {
    printf("; used regs:\n");
    while( my($r, $flag) = each(%$g) ) {
      printf(";  %sR%d: %X", $r & UR ? 'U' : '', $r & 0xff, $flag);
      printf(" write") if ( $flag & 0x80 );
      printf(" reuse") if ( $flag & 0x40 );
      printf(" read")  if ( $flag & 0x20 );
      printf("\n");
    }
  }
  if ( defined $pr ) {
    printf("; used predicates:\n");
    while( my($r, $flag) = each(%$pr) ) {
      printf(";  %sP%d: %d\n", $r & UR ? 'U' : '', $r & 0x7, $flag);
    }
  }
}

# dump CC for current instruction
sub dump_snap_cc
{
  my $cc = shift;
  return unless defined($cc);
  printf("; CC %s\n", 1 == $cc ? 'read' : 'write');
}

# dump BD for current instruction
sub dump_snap_bd
{
  my $bdh = shift;
  return unless defined($bdh);
  while (my ($idx, $v) = each %$bdh ) {
    my $what = '';
    $what = ' read' if ( $v & 1 );
    $what = ' write' if ( $v & 2 );
    printf("; B%d%s\n", $idx, $what);
  }
}

# check if found instruction for reuse really has reusage mask
# args:
#  [ offset, mask ] from collect_reuse
#  register index
#  is universal register
# returns [ attribute_name, tab_index if attr in table ]
sub resolve_rusage
{
  my($rt, $ridx, $is_u) = @_;
  my $off = $rt->[0];
  printf("resolve_rusage at %X for %X is_u %d\n", $off, $ridx, $is_u) if defined($opt_d);
  if ( !$g_ced->off($off) ) {
    carp("off $off failed");
    $gU_dis_failed++;
    return 0;
  }
  my $pr = rh_ops($rt->[1]);
  if ( defined $pr ) {
    my $rname = rkey($pr, $is_u);
    return 0 unless defined($rname);
    my $r_value = $g_ced->get($rname);
    if ( defined $r_value && $g_ced->get($rname) == $ridx ) { # sanity check
      my $reuse_name = reuse_attr($pr);
      # reuse_src_e and next are efields while reuse_src_a is table field, so check both
      my $t_idx = $g_ced->has_tfield($reuse_name);
      if ( defined($t_idx) || $g_ced->efield($reuse_name) ) {
        printf(" %s", $reuse_name) if defined($opt_v);
        return [ $reuse_name, $t_idx ] unless($g_ced->get($reuse_name));
        return 0;
      }
    }
  } else {
    # well, lets do some brute-force
    for my $t ( Cubin::Ced::ISRC_A() .. Cubin::Ced::ISRC_I() ) {
      my $rname = rkey($t, $is_u);
      next unless $rname;
      my $r_value = $g_ced->get($rname);
      next if ( !defined($r_value) || $r_value != $ridx );
      my $reuse_name = reuse_attr($t);
      my $t_idx = $g_ced->has_tfield($reuse_name);
      if ( defined($t_idx) || $g_ced->efield($reuse_name) ) {
        printf(" %s", $reuse_name) if defined($opt_v);
        return [ $reuse_name, $t_idx ] unless($g_ced->get($reuse_name));
        return 0;
      }
    }
  }
  $gU_not_found++;
  0;
}

# dump track of predicates
# args: RegTrack, map where keys are predicates and prefix U for universal
sub dump_ps
{
  my($rt, $rs, $pfx) = @_;
  my $is_u = $pfx ne '';
  my $res = 0;
  foreach my $k ( sort { $a <=> $b } keys %$rs ) {
    my $l = $is_u ? $rt->up($k) : $rt->p($k);
    next unless defined($l);
    printf("; %sP%d\n", $pfx, $k);
    $res++;
    foreach my $ar ( @$l ) {
      printf(";   %X", $ar->[0]); # offset
      printf(" mask %X", $ar->[1]) if defined($opt_d);
      # check predicate
      if ( defined $ar->[3] ) {
        my $pr = rh_pred($ar->[1]);
        # for @P there will be rh_pred having the same value as our key k - then ingore it
        # else you can't use pfx bcs there can be instruction like @UP1 setp p2
        printf(" @%sP%d", rh_upred($ar->[1]) ? 'U' : '', $pr)  if ( $pr != $k );
      }
      printf(" <-") if ( $ar->[2] );
      # finally add new line
      printf("\n");
    }
  }
  $res;
}

# dump track of (u)gprs
# args: RegTrack, map where keys are regs and prefix U for universal
# format of each list entry see in fill_reg file Ced.xs
sub dump_gpr
{
  my($rt, $rs, $pfx) = @_;
  my $is_u = $pfx ne '';
  my $res = 0;
  foreach my $k ( sort { $a <=> $b } keys %$rs ) {
    my $l = $is_u ? $rt->ur($k) : $rt->r($k);
    next unless defined($l);
    printf("; %sR%d\n", $pfx, $k);
    $res++;
    foreach my $ar ( @$l ) {
      printf(";   %X", $ar->[0]); # offset
      printf(" mask %X", $ar->[1]) if defined($opt_d);
      # check predicate
      if ( defined $ar->[3] ) {
        my $pr = rh_pred($ar->[1]);
        printf(" @%sP%d", rh_upred($ar->[1]) ? 'U' : '', $pr);
      }
      my $is_comp = rh_comp($ar->[1]);
      if ( $ar->[2] ) { # check is_write
        printf(" %s", $is_comp ? 'W' : '<-');
      }
      # windex
      my $wi = rh_widx($ar->[1]);
      printf(" w %d", $wi) if ( $wi );
      # for compound also dump it's prop
      if ( $is_comp ) {
        my $pr = rh_ops($ar->[1]);
        if ( defined $pr ) {
          my $pr_name = PR_name($pr);
          printf(" [%s]", $pr_name) if defined($pr_name);
        }
      }
      printf(" reuse") if ( rh_reuse($ar->[1]) );
      # last is type
      if ( defined $ar->[4] ) {
        my $t_name = PType_name($ar->[4]);
        printf(" %s", $t_name) if defined($t_name);
      }
      # finally add new line
      printf("\n");
    }
    # check possibly registers reuse
    if ( defined $opt_U ) {
      my $reus = collect_reuse($l);
      if ( defined $reus ) {
        my $r_size = scalar @$reus;
        printf("; %d reuses:\n", $r_size);
        $gU_found += $r_size;
        for my $ru ( @$reus ) {
          printf(";   %X mask %d", $ru->[0], $ru->[1]);
          my $can_reuse = resolve_rusage($ru, $k, $is_u);
          if ( $can_reuse ) {
            $gU_solved++;
            printf(" can patch") if defined($opt_v);
            if ( defined $opt_P ) {
              my $pres = $g_ced->patch( $can_reuse->[0], 1 );
              my $pends = $g_ced->ptabs();
              if ( $pends ) {
                $gU_bad_tabs++;
              } elsif ( $pres ) { $gU_patched++; }
              printf(" %s $pres ptabs %d line %d", $can_reuse->[0], $pends, $g_ced->ins_line()) if defined($opt_v);
            }
          }
          printf("\n");
        }
      }
    }
  }
  $res;
}

sub dump_rt
{
  my $rt = shift;
  return if ( $rt->empty() );
  my $cbs = $rt->cbs();
  if ( defined $cbs ) {
    printf(";;; Const banks\n");
    foreach my $cb ( @$cbs ) {
      printf(";  at %X idx %d off %X %X\n", $cb->[0], $cb->[1], $cb->[2], $cb->[3]);
    }
  }
  my $ps = $rt->ps();
  if ( defined $ps && scalar keys %$ps ) {
    printf(";;; Predicates\n");
    dump_ps($rt, $ps, '');
  }
  my $ups = $rt->ups();
  if ( defined $ups && scalar keys %$ups ) {
    printf(";;; UPredicates\n");
    dump_ps($rt, $ups, 'U');
  }
  my $rs = $rt->rs();
  if ( defined $rs && scalar keys %$rs ) {
    printf(";;; GPRs\n");
    dump_gpr($rt, $rs, '');
  }
  my $urs = $rt->urs();
  if ( defined $urs && scalar keys %$urs) {
    printf(";;; Universal Regs\n");
    dump_gpr($rt, $urs, 'U');
  }
}

# logic for checking regs/predicates interleaving
# preds filling in merge_preds - they are map where key is pred number and value is int - we need check 2 for write operation
sub dep_preds
{
  my($cur, $up) = @_;
  # reset bcs we have return in middle of while each
  keys %$cur;
  while( my($k, $v) = each %$cur ) {
    next if ( !($v & 1) ); # ignore non-read
    next if ( !exists $up->{$k} );
    if ( $up->{$k} & 2 ) {
      printf("; dep from pred %d\n", $k) if defined($opt_d);
      return 1;
    }
  }
  0;
}

# regs filling in gprs - they are map where key is reg number
# value is 0x80 for write, 0x20 for read
sub dep_regs
{
  my($cur, $up) = @_;
  # reset bcs we have return in middle of while each
  keys %$cur;
  while( my($k, $v) = each %$cur ) {
    next if ( ($v & 0x80) && !($v & 0x20) ); # write-only
    next if ( !exists $up->{$k} );
    if ( $up->{$k} & 0x80 ) {
      printf("; dep from reg %d\n", $k) if defined($opt_d);
      return 1;
    }
  }
  0;
}

sub int_preds
{
  my($cur, $up) = @_;
  dep_preds($cur, $up) || dep_preds($up, $cur);
}

sub int_regs
{
  my($cur, $up) = @_;
  dep_regs($cur, $up) || dep_regs($up, $cur);
}

sub block_with_exit
{
  my $b = shift;
  return 1 if ( defined($b->[17]) && $b->[17] );
  0;
}

# curr instr snap in block->[8], prev in block->[9]
# return 1 if 2 instrs are interleaved on some register/predicate
sub is_interleaved
{
  my $b = shift;
  return 0 unless(defined($b->[8]) && defined($b->[9]));
  my $curr = $b->[8];
  my $prev = $b->[9];
  my $res = 0;
  $res += int_preds($curr->[1], $prev->[1]) if ( defined($curr->[1]) && defined($prev->[1]) );
  $res += int_regs($curr->[0], $prev->[0]) if ( defined($curr->[0]) && defined($prev->[0]) );
  $res;
}

sub gdisasm
{
  my $dg = shift;
  my $in_lm = in_lmode();
  for my $block ( @$dg ) {
    my $off = $block->[0];
    my $block_off = $g_ced->block_off($off);
    # check if off starts at block boundary
    $off += 8 if ( $g_w < 128 && $off == $block_off );
    if ( !$g_ced->off($off) ) {
      carp("cannot set offset $off");
      next;
    }
    next_yblock($off) if defined($opt_Y);
    # per-block data
    my $sctx = make_sctx();
    head_syms($block_off, $off);
    my $rt;
    $rt = Cubin::Ced::RegTrack->new() if defined($opt_t);
    my $idx = 0;
    # disasm every instruction in this block
    my $prof = prof(2) if defined $opt_i;
    do {
      my $may_swap = 0;
      $off = $g_ced->get_off();
      my $res = dump_ins($off, $sctx, $block, $rt);
      # check shared barriers
      if ( defined $opt_b ) {
        my $sc = sched_check($block);
        printf("; shared barrier(s) %d\n", $sc) if ( $sc );
        # check if we don't share any barriers
        $may_swap = 1 if ( defined($opt_s) && $res && !$sc );
      }
      # dump snap
      if ( $res && defined($rt) ) {
        printf("; mask %X mask2 %X\n", $rt->mask(), $rt->mask2()) if defined($opt_v);
        if ( defined $opt_R ) {
          $block->[13]->[19] = $g_ced->relax_lat();
          ++$g_R[0] if ( defined $block->[13]->[19] );
        }
        dump_snap_cc($rt->cc());
        my $sbd = $rt->snap_bd();
        if ( defined $sbd ) {
          dump_snap_bd($sbd);
          snap_bd2T($sbd, $block) if defined($opt_T);
        }
        my($g, $pr) = $rt->snap();
        if ( defined($g) || defined($pr) ) {
          dump_snap($g, $pr);
          snap2T($g, $block) if defined($opt_T);
          if ( defined $opt_l ) {
            $g_ced->track_lat($rt, $block->[11], defined $opt_d);
            track2lat($block->[16], $g, $pr);
          }
        }
        add_ruc($block, $off, $g) if ( defined($g) && defined($opt_u) );
        if ( $in_lm ) {
          # store address of next instruction in previous - it is last in block->[18] before push
          $block->[18]->[-1]->[0]->[18] = $block->[13]->[0] if ( scalar @{ $block->[18] } );
          # store pair [ current instr, current latency ] in block->[18]
          push @{ $block->[18] }, [ $block->[13], $block->[16]->[4] ];
          if ( defined $opt_s ) {
            # compare snap from current at index 8 with prev at index 9
            if ( !$idx ) {
              # no prev - just store current in ->[9]
              $block->[9] = [ $g, $pr ];
            } else {
              $block->[8] = [ $g, $pr ];
              my $inter = is_interleaved($block);
              if ( $may_swap && !$inter ) {
                my $gain = can_swap($block); # applied config
                if ( defined($gain) && $gain > 0) {
                  my $scand = [ $idx - 1, $gain, $block->[14], $block->[13] ];
                  add_potential_swap($block->[14], $block->[13]) if defined($opt_S);
                  # put pair of candidates to block->[19] list
                  if ( defined $block->[19] ) {
                    push @{$block->[19]}, $scand;
                  } else {
                    $block->[19] = [ $scand ];
                  }
                  printf("; Can swap %X (idx %d) to reduce %d\n", $block->[13]->[0], $idx, $gain);
                }
              }
            }
            # shift for next instruction
            $block->[9] = $block->[8];
            $block->[8] = undef;
          }
        }
      }
      # swap -s data
      if ( defined $opt_s ) {
        if ( !$res ) {
          $block->[14] = [];
        } else {
          $gs_total++;
          $block->[14] = $block->[13];
        }
      }
      $block->[13] = [];
      $rt->snap_clear() if ( defined $rt );
      $idx++;
    } while( $g_ced->next_off() < $block->[1]->[1] && $g_ced->next() );
    $prof->() if defined $prof;
    # do block post-processing of block here
    if ( defined $rt ) {
      $rt->finalize();
      if ( $in_lm ) {
        $g_ced->track_waw($rt, $block->[12]->[0]);
        $g_ced->track_war($rt, $block->[12]->[1]);
        my $lsize = scalar @{ $block->[18] };
        if ( $lsize ) {
          if ( defined $opt_d ) {
            dump_tracked_lat($block);
            dump_war_hash($block);
            dump_waw_hash($block);
            dump_rush_e($block);
          }
          traverse_lat($block, $lsize);
          if ( defined($opt_P) && defined($block->[15]) && !block_with_exit($block) ) {
            # try to swap
            dump_swap_list($block) ; # if defined($opt_d);
            post_process_swaps($block);
          }
        }
      }
      if ( defined $opt_T ) {
        add_rw0($rt);
        my $v = $rt->r_cnt();
        $g_rsT[5] += $v if $v;
        $v = $rt->ur_cnt();
        $g_rsT[6] += $v if $v;
        $v = $rt->p_cnt();
        $g_rsT[7] += $v if $v;
        $v = $rt->up_cnt();
        $g_rsT[8] += $v if $v;
        $v = $rt->bd_cnt();
        $g_rsT[9] += $v if $v;
      }
      dump_rt($rt);
      dump_t2l($block->[16]) if ( defined($opt_l) && defined($opt_v) );
    }
  }
}

=pod

=head1 CFG functions

Seems that recovering of CFG belongs to the category 'everyone has known for a long time'
In reality google gives hard to implement algos like L<https://nicolo.dev/en/blog/role-control-flow-graph-static-analysis/>
So I invented my own - sure bcs of NIH syndrome

=head2 Some theory

Basic block typically can have 1 or 2 out edges - like in case of conditional branch you will have link from those branch and
link to next instruction
However in SASS Indirect Branches have corresponding IBT in attributes and can contain several targets

The next problem is how to split already found blocks. Lets check couple of code fragments:

=begin text

  STG.E [R10], R12                Block A              BRA L_1
label: ; can be obtained from code located below
  ..                              Block B

=end text

for left code we need to add link from A to B
for right code - no, bcs it ends with unconditional branch
So at least we must keep addresses of unconditional branches to avoid linking with next block

And also there are strange dead-loops like

=begin text

.L_x_4:
 BRA `(.L_x_4)
 NOP

=end text

I don't want to add such blocks at all

And finally we can have symbols in unpredictable places - lets check another couple of blocks

=begin text

  STG.E [R10], R12      Block A     @P1 BRA L_X
symbol: ; some local/global function
   ...                  Block B

=end text

Seems that we must close previous block and start new one, adding link from A to B

=head2 Complexity of algorithm

=over

=item Pass 1 - collect labels, complexity is O(N) where N is number of instructions and we need to lookup in Ibt each processed instruction -
this can be done with sorted list of IBT sources

=item Pass 2 - sort O(m * log(m)) + O(m) where m is amount of blocks + markers

=item Pass 3 - resolve block back-links. If we have M blocks - each can have M - 1 back references, resolving can use binary search
(implemented in sub bin_sac), so total O(M * (M / 2) * log(M))

=back

=cut
# args: back-refs map, to addr, from
sub add_label
{
 my($br, $addr, $from) = @_;
 # check if it exists
 if ( exists $br->{$addr} ) {
   push @{ $br->{$addr} }, $from;
 } else {
   $br->{$addr} = [ $from ];
 }
}

sub get_block_type
{
  my $bl = shift;
  return ' B' if ( 1 == $bl->[1]->[0] );
  return ' S' if ( 2 == $bl->[1]->[0] );
  return ' E' if ( $bl->[17] );
  '';
}

sub dump_blocks
{
  my($br, $resolved) = @_;
  foreach my $bl ( @$br ) {
    printf("block %X till %X%s", $bl->[0], $bl->[1]->[1], get_block_type($bl));
    printf(" sym %d", $bl->[2]) if ( defined $bl->[2] );
    printf(":\n");
    if ( $resolved ) {
      for my $r ( sort { $a <=> $b } keys %{ $bl->[3] } ) {
        my $br = $bl->[3]->{$r};
        printf(" %X -> %X%s\n", $r, $br->[0], get_block_type($br));
      }
    } else {
     printf(" %X", $_) for ( sort { $a <=> $b } keys %{ $bl->[3] } );
    }
    printf("\n");
  }
}

sub get_ibt
{
  my $id = $g_attrs->grep(0x34);
  return unless defined($id);
  return $g_attrs->value($id->[0]->{'id'});
}

# merge IBTs from $gs_ibt with back-refs
sub merge_ibts
{
  my $br = shift;
  return unless defined($gs_ibt);
# print "Ibt " . Dumper($gs_ibt);
  # format of ibt from collect - key is address of destination, value is [ list of sources ]
  # we just copy it to br map to avoind patching of original $gs_ibt
  $br->{$_} = $gs_ibt->{$_} for ( keys %$gs_ibt );
  # get original IBTs
  my $ib_values = get_ibt();
  return unless defined($ib_values);
  # and make sorted array of source instructions
  my @res;
  push @res, $_ for ( sort { $a <=> $b } keys %$ib_values );
  \@res;
}

# check if some instruction with label is 'pre' - see details at
#  https://docs.nvidia.com/cuda/archive/12.2.1/cuda-binary-utilities/index.html#maxwell-and-pascal-instruction-set
sub is_pre
{
  return 0 if ( $g_w > 88 );
  my $n = $g_ced->ins_name();
  return ($n eq 'PRET' || $n eq 'PBK' || $n eq 'PCNT' || $n eq 'PEXIT' );
}

sub is_depbar
{
  'DEPBAR' eq $g_ced->ins_name();
}

# MEM_SCBD_TYPE filled only since sm90
sub is_bssy
{
  'BSSY' eq $g_ced->ins_name();
}

my %s_bb_end = (
 BPT => 3,
 BRA => 3,
 BREAK => 3,
 BRX => 3,
 BRXU => 3,
 EXIT => 3,
 JMP => 3,
 JMX => 3,
 JMXU => 3,
 KILL => 3,
 RET => 3,
);

sub is_bb_end
{
  return if ( $g_sm >= 0x5a ); # >= sm90
  my $iname = $g_ced->ins_name();
  return $s_bb_end{$iname} if exists($s_bb_end{$iname});
  undef;
}

# build cfg graph
# args: start address, section size
sub dg
{
  my($code_off, $s_size) = @_;
  my %br; # map of branches and markers
  my $ibs = merge_ibts(\%br);
  my($ib_curr, $ib_size, %back_edges);
  if ( defined $ibs ) {
    $ib_curr = 0;
    $ib_size = scalar(@$ibs);
  }
  my $check_ibt = sub {
    my $off = shift;
    return 0 unless defined($ibs);
    return 0 if ( $ib_curr >= $ib_size );
    if ( $ibs->[$ib_curr] == $off ) {
      $ib_curr++;
      return 1;
    }
    0;
  };
  # first pass - collect links and marks in br map
  my $has_prev; # if we should add link from previous instruction
  my $add_prev = sub {
   my $of = shift;
   if ( defined $has_prev ) {
     add_label(\%br, $of, $has_prev);
     undef $has_prev;
   }
  };
  my $cnd_sub = sub {
   my($cond, $off) = @_;
   if ( $cond ) { $has_prev = $off; }
   else { undef $has_prev; }
  };
  my $off; # at end will hold last processed address
  do {
    $off = $g_ced->get_off();
    gcheck_sym(\%br, $off);
    my $skip = is_skip();
    if ( $skip ) {
      $add_prev->($off);
      goto TI;
    }
    $g_cycls[2]++;
    my $brt = $g_ced->ins_brt();
    my $cond = $g_ced->has_pred();
    my $scbd_type;
    my $link_prev = sub {
      $add_prev->($off);
      $cnd_sub->($cond, $off);
      $br{$off+1} = 1 if ( !$cond );
    };
    # check if this is IBT
    if ( $check_ibt->($off) ) {
      printf("ibt at %X\n", $off) if defined($opt_d);
      # nothing to add - br arleady has IBT labels
      $link_prev->();
      goto TI;
    }
    # check if have some branch
    my $is_dl = 0;
    my $added = 0;
    my $pre = 0;
    if ( $brt == Cubin::Ced::BRT_RETURN || $brt == Cubin::Ced::BRT_BRANCHOUT ) {
      # return/exit don't have address - so logic is the same as for IBT
      $link_prev->();
      goto TI;
    }
    my $i_bssy = 0;
    my($rel, $is_a) = has_rel($off);
    # ignore instr having relocs
    unless($rel && $is_a) {
      $i_bssy = is_bssy();
      my $addl = $g_ced->ins_clabs();
      if ( defined($addl) ) {
        $added = 1;
        if ( $addl == $off ) { # this is dead-loop
          $is_dl = 1;
        } else {
          $g_cycls[3]++;
          if ( $addl < $off ) {
            $back_edges{$addl}++;
            $g_cycls[1]++;
          }
          add_label(\%br, $addl, $off);
          $pre = is_pre();
          $scbd_type = $g_ced->ins_scbd_type();
          $gs_loffs->{$addl} = 0; # this is really some new label - store it for later disasm too
        }
      }
    }
    # link with prev instr
    $add_prev->($off) unless($is_dl);
    if ( $added ) {
printf("%X scbd_type %d bssy %d\n", $off, $scbd_type, $i_bssy) if ($scbd_type && defined($opt_d));
      if ( $i_bssy || (defined($scbd_type) && 1 == $scbd_type) ) { # 1 - BARRIER_INST
        $has_prev = $off;
      } # check if we have conditional branch
      elsif ( $pre ) { $cnd_sub->($pre, $off); }
      else { $cnd_sub->($cond, $off) if ( $brt ); }
      # check if we need to put marker
      if ( $is_dl ) {
         $br{$off+1} = -1; # put dead-loop marker
      } elsif ( !$i_bssy && $brt != Cubin::Ced::BRT_CALL && !$cond ) { $br{$off+1} = 1; }
    }
TI:
  } while( $g_ced->next_off() < $s_size && $g_ced->next() );
  # make sorted array
  my @sorted = sort { $a->[0] <=> $b->[0] } map {
   [ $_, $br{$_} ]
   } keys %br;
  return unless scalar(@sorted);
  # dump what we collected
  if ( defined $opt_d ) {
    foreach my $s (@sorted) {
      printf("%X:", $s->[0]);
      if ( 'ARRAY' eq ref $s->[1] ) {
        printf(" %X", $_) for sort { $a <=> $b } @{ $s->[1] };
      } else {
        if ( 2 == ($s->[0] & 7) ) { printf(" symbol %d", $s->[1]); }
        else { printf(" marker %d", $s->[1]); }
      }
      printf("\n");
    }
  }
=comment
  pass 2 - make blocks, complexity O(m) where m is number of marks/symbols/back references in @sorted array
  indices in block:
   [0] - start address
   [1] - [ type of block, last address]
   [2] - symbol index or undef
   [3] - map with back-refs
  below is data for barriers tracking - used in process_sched & check_sched
   [4] - array of wait or undef
   [5] - map of read/write
   [6] - array of wait for previous instruction
   [7] - map of read/write for previous instruction
  registers tracking (-t option):
   [8] - snap array from current instruction
   [9] - snap array from previous instruction
  [10] - map with currently reused registers - for -u option
   latency tables (-l option):
  [11] - hash for track_lat
  [12] - [ hash for WaW, WaR ] - must be filled atrer rt finalize
   to find swappable instructions (-s option) we need more sophisticated data to keep some instructions properties
   I chose array, indices (first 7 from dump_ins) are
    * 0 - offset
    * 1 - instruction name
    * 2 - full instruction text
    * 3 - has rel offset
    * 4 - has rela offset
    * 5 - brt
    * 6 - has cond
    * 7 - pair [ stall count, kv[USCHED] ] - filled in process_sched
    * 8 - is dual - filled in process_sched
    * 9 - has branch like BSSY
    * 10 - VQ predicate, filled in dump_ins
    * 11 - min_wait, filled in dump_ins too
    * 12 - possible usched_info enum values from Ced::check_tab, must be extracted on instruction so also filled in dump_ins
    * 13 - mask of CC ops for old SM, 1 - read, 2 - write
    * 14 - scbd_type is ENDING_INST
    * 15 - scbd, should skip if it is SINK (3) - for strange instructions like UTMALDG
    * 16 - sidl has _CAS suffix
    * 17 - has wait
    * 18 - address of next instruction
    * 19 - relaxed latency from relax_lat
    * 20 - is delay plop instruction
    * 21 - is DEPBAR
    * 22 - TBC
  [13] - properties for current instruction
  [14] - properties for previous instruction
  [15] - array of pairs [ prev, curr ] for processing at end of block
  [16] - latency data state [ current stall count, current latency, had bad, instr off ]
    with -l 4th item is latency_data [ current stall, latency from ins_lat, instr_off, ins_stall ]
  [17] - if this block contains unconditional EXIT
  [18] - array of [ instr_prop, latency_data, ...]
  [19] - for -s array of swap candidates where each item is [ index of first instruction, possible gain, prev, curr ]
  [20] - for -e array [ map { second } -> first, [ current state from get_pred ], offset of prev ]
=cut
  my @bbs;
  my $add_block = sub {
    my $off = shift;
    my @res = ( $off );
    my %bl;
    $res[3] = \%bl;
    push @bbs, \@res;
    if ( defined $opt_u ) {
      my %ruc;
      $res[10] = \%ruc;
    }
    if ( defined($opt_g) || defined($opt_s) || defined($opt_l) ) {
      my @tmp;
      $res[13] = \@tmp;
    }
    my @la = ( 0, 0, 0, 0 );
    if ( defined $opt_l ) {
      my(%lm, %ru, %pu, %tl, %waw, %war);
      $res[11] = \%tl;
      $res[12] = [ \%waw, \%war ];
      push @la, undef;# 4 - current pair
      push @la, \%lm; # 5 - map instruction offset -> [ rolling stall, latency, regs usage offset, predicates usage offset ]
      push @la, \%ru; # 6 - map for regs usage
      push @la, \%pu; # 7 - map for predicates usage
    }
    $res[16] = \@la;
    if ( in_lmode() ) {
      my @tmp;
      $res[18] = \@tmp;
      if ( defined $opt_e ) {
        my %pairs;
        $res[20] = [ \%pairs, undef ];
      }
    }
    \@res;
  };
  my $cb;
  my $close_block = sub {
    my $addr = shift;
    my $type = 0;
    $type = 2 if ( $cb->[0] == $code_off );
    $type = 1 if ( exists $back_edges{$cb->[0]} );
printf("close_block addr %X type %d\n", $addr, $type) if ( defined $opt_d );
    $cb->[1] = [ $type, $addr ];
    undef $cb;
  };
  # check if we need to add first block
  my $need_firstb = 1;
  $need_firstb = 0 if ( scalar(@sorted) && 'ARRAY' eq $sorted[0]->[1] && $sorted[0]->[0] <= $code_off );
printf("need_firstb %d\n", $need_firstb) if ( defined $opt_d );
  $cb = $add_block->($code_off) if ( $need_firstb );
  # closure to link curr block in $cb with some prev
  my $prev_blink = sub {
    my $pblock = shift;
    $cb->[3]->{$pblock->[0]} = 1;
  };
  foreach my $cop ( @sorted ) {
# we have 8 cases here
# has block  current operand  what to do
#   N          sym            add new block and add symbol
#   Y          sym            close prev block and start new, also add symbol
#   N        dead loop        skip
#   Y        dead loop        close prev block
#   N        back ref         add new block and back ref to it
#   Y        back ref         put back ref to current block
#   N         marker          wtf? add new block with single instruction - don't know if it has sence
#   Y         marker          close prev block
    my $prev_block = $cb;
    if ( 'ARRAY' eq ref $cop->[1] ) {
      my $need_close = 0;
      if ( defined $cb ) {
        # check if all labels located in current block
        for ( @{ $cop->[1] } ) {
          if ( $_ < $cb->[0] || $_ > $cop->[0] ) {
            $need_close++;
            last;
          }
        }
      }
      $close_block->($cop->[0]-1) if ( $need_close && $cop->[0] > $code_off );
      $cb = $add_block->($cop->[0])  unless $cb;
printf("cop %X need_close %d prev %s\n", $cop->[0], $need_close, defined($prev_block) ? 'Y' : 'N') if defined($opt_d);
      if ( $need_close && defined($prev_block) ) { # add link from prev block to this
        $prev_blink->($prev_block);
      }
      $cb->[3]->{$_} = 0 for ( @{ $cop->[1] } );
      next;
    }
    my $kind = $cop->[0] & 7;
    my $curr_off = $cop->[0] - $kind;
    if ( 2 == $kind ) { # symbol
      unless($cb) {
        $cb = $add_block->($curr_off);
        $cb->[2] = $cop->[1];
        # add link from prev block to newly created
        $prev_blink->($prev_block) if ( defined $prev_block );
        next;
      }
      unless(defined $cb->[2]) {
        $cb->[2] = $cop->[1];
        next;
      }
      # we have some block with symbol and now new symbol - wtf?
      # ok, close prev and make new block
      $close_block->(1+$g_ced->prev_off($curr_off));
      $cb = $add_block->($curr_off);
      $cb->[2] = $cop->[1];
      # add link from prev block to newly created
      $prev_blink->($prev_block) if ( defined $prev_block );
      next;
    }
    # marker or dead loop
    if ( -1 == $cop->[1] ) {
      $close_block->(1+$g_ced->prev_off($curr_off)) if defined($cb);
      next;
    }
    if ( defined $cb ) {
      $close_block->(1+$curr_off);
      next;
    }
    # Как будто, как будто... Только я зачем тут-то?
  }
  # check if last block has last addr
  if ( scalar @bbs ) {
    my $lb = $bbs[-1];
    $lb->[1] = [ exists $back_edges{ $lb->[0] }, $off + 1 ] unless( defined $lb->[1] );
  }
  dump_blocks(\@bbs, 0) if ( defined $opt_d );
  # pass 3 - resolve all back-references to blocks (now they are just offsets)
  # surprisingly this is most compute-intensive part - if we have M blocks then complexity will be O(M * M * log(M))
  # clojure for bin_sac
  my $bs_cb = sub {
    my($br, $addr) = @_;
    return 0 if ( $addr >= $br->[0] && $addr < $br->[1]->[1] );
    return 1 if ( $br->[0] > $addr );
    -1;
  };
  foreach $cb ( @bbs ) {
    my $brs = $cb->[3];
    my %blinks;
    foreach my $addr ( keys %$brs ) {
      next if ( $addr >= $cb->[0] && $addr < $cb->[1]->[1] ); # skip self refs - to avoid expensive bin_sac call
      my($idx, $found) = bin_sac(\@bbs, $bs_cb, $addr);
      next unless defined($found);
      next if ( $found == $cb ); # skip self references
      $blinks{$addr} = $found;
    }
    $cb->[3] = \%blinks;
  }
  if ( defined $opt_d ) {
    printf("--- with fixed back refs\n");
    dump_blocks(\@bbs, 1);
  }
  # finally return blocks
  $g_cycls[0] += scalar @bbs;
  \@bbs;
}

sub demangle
{
  my $s = shift;
  my($fh);
  $s =~ s/^\.text\.//;
  return unless open($fh,'-|', 'c++filt ' . $s);
  my $res = <$fh>;
  close $fh;
  return unless defined($res);
  $res =~ s/\n//g;
  printf("#> %s\n", $res);
}

### main
my $state = getopts("AabdeGgilmPpRrSsTtUuvwY:zC:f:");
usage() if ( !$state );
if ( -1 == $#ARGV ) {
  printf("where is arg?\n");
  exit(5);
}
# some options validation
croak("you can track registers only with -g option") if ( defined($opt_t) && !defined($opt_g) );
croak("-u must be used with -t option") if ( defined($opt_u) && !defined($opt_t) );
croak("-U must be used with -t option") if ( defined($opt_U) && !defined($opt_t) );
croak("-Y must be used with -g option") if ( defined($opt_Y) && !defined($opt_g) );
if ( defined $opt_s ) {
 croak("-s must be used with -l option") unless defined($opt_l);
 croak("-s and -P for real patch must process relocs with -r") if ( defined($opt_P) && !defined($opt_r) );
}
if ( defined $opt_l ) {
 croak("you can use -l only with CFG -g option") unless defined($opt_g);
 croak("-l must be used wuth -t option") unless defined($opt_t);
 croak("-l must be used with -b option") unless defined($opt_b);
}
croak("-T must be used with -t & -g") if ( defined($opt_T) && (!defined($opt_t) || !defined($opt_g)) );
# read config
read_config($opt_C) if defined($opt_C);

# process -f
my $s_filt;

if ( defined $opt_f ) {
  my @tmp = map { $_ =~ s/\s//g; $_ } split /,/, $opt_f;
  $s_filt = \@tmp if scalar(@tmp);
}

# arg - section from exs list
sub sect_filt
{
  my $s = shift;
  return 1 unless defined($s_filt);
  foreach my $f ( @$s_filt ) {
    return 1 if ( -1 != index( $s->[1], $f ) );
  }
  0;
}

# load elf, symbols, ced & attrs
$g_elf = Elf::Reader->new($ARGV[0]);
die("cannot open $ARGV[0]") unless defined($g_elf);
$g_syms = read_symbols($g_elf);
if ( defined $g_syms ) {
  my @tmp = grep { $_->[0] ne '' && $_->[4] != STT_SECTION && $_->[4] != STT_FILE } @$g_syms;
  $g_afsyms = \@tmp;
}
$g_ced = Cubin::Ced->new($g_elf);
die("cannot load cubin $ARGV[0]") unless defined($g_ced);
$g_ced->optv(1) if defined($opt_v);
$g_w = $g_ced->width();
$g_sm = $g_ced->sm_num();
$g_urz = $g_ced->urz();
if ( defined $opt_v ) {
  printf("SM %s width %d block_mask %d\n", $g_ced->sm_name(), $g_w, $g_ced->block_mask());
}
my @es = exs($g_elf);
die("Empty cubin $ARGV[0]") unless scalar(@es);
if ( defined $opt_G ) {
  foreach my $s ( @es ) {
    demangle($s->[1]);
    printf("# size %X\n", $s->[9]);
    printf("%s\n", $s->[1]);
  }
  exit(0);
}
open_ycsv() if defined($opt_Y);
$g_attrs = Cubin::Attrs->new($g_elf);
dir("Attrs failed on $ARGV[0]") unless defined($g_attrs);
printf("%d sections with code\n", scalar(@es)) if defined($opt_v);
# read attrs from file-wide section .nv.info
$g_gattrs = $g_attrs->get_sym_attrs($g_nv_idx = Cubin::Attrs::nv_info($g_elf));

# we have list of sections in @es
foreach my $s ( @es ) {
 next unless( sect_filt($s) );
 my $ext;
 my $a_idx = $g_attrs->try($s->[0]);
 if ( defined $a_idx ) {
   my $prof = prof(0);
   # dump current section
   printf("[%d] attrs in %d size %X %s\n", $s->[0], $a_idx, $s->[9], $s->[1]);
   # try to extract externals
   next if ( !$g_attrs->read($a_idx) );
   $ext = $g_attrs->grep(0xf);
   if ( defined $opt_A ) {
     $g_sann = $g_attrs->ann();
     ($g_ulb_idx, $g_ulb) = $g_attrs->get_ulb();
   }
   $prof->() if defined($prof);
 } else {
   $g_attrs->clear();
   undef $g_sann;
   undef $g_ulb_idx; undef $g_ulb;
 }
 # section setup
 setup_syms($s->[0]);
 dump_ext($ext->[0]) if defined($ext);
 dump_cparams();
 ($gs_loffs, $gs_ibt) = $g_attrs->collect();
 $gs_mbar = $g_attrs->mbars();
 # relocs
 if ( defined $opt_r ) {
   $gs_rel_idx = $g_attrs->try_rel($s->[0]);
   if ( defined($gs_rel_idx) ) {
     dump_rels('REL', $s->[0], $gs_rel_idx);
   } else { undef $gs_rel; }
   $gs_rela_idx = $g_attrs->try_rela($s->[0]);
   if ( defined($gs_rela_idx) ) {
     dump_rels('RELA', $s->[0], $gs_rela_idx);
   } else { undef $gs_rela; }
 }
 # setup section filter
 $gcdf = filter_gcd($s->[1]);
 # setup ced
 die("cannot setup section $s->[0]") unless $g_ced->set_s($s->[0]);
 my $off = $g_w == 128 ? 0: 8;
 die("initial offset") unless $g_ced->off($off);
 $g_ydist[2] = $s->[1]; # store section name
 if ( defined $opt_g ) {
   reseT();
   my $prof = prof(1);
   my $graph = dg($off, $s->[9]); # args - start of code offset bcs we need at least 2 passes, section size
   $prof->() if defined $prof;
   sym_reset();
   gdisasm($graph);
   dump_T($graph) if defined($opt_T);
 } else { disasm($s->[9]); }  # arg - section size
}
dump_ruc() if defined($opt_u);
dump_rU() if ( defined $opt_U );
dump_barstat() if defined($opt_b);
if ( defined $opt_Y ) {
  dump_yhash(\%g_ynoY, 'Instructions having req_bit_set without yield');
  dump_yhash(\%g_ynoY_p, 'Instructions with predicates having req_bit_set without yield');
  dump_yhash(\%g_ynoreq, 'Instructions having yield without req_bit_set');
  dump_yhash(\%g_ynoreq_p, 'Instructions with predicates having yield without req_bit_set');
  if ( $g_ydist[0] && $g_ydist[1] ) {
    printf("Avg distance between yields %f (%d yields, roll %d)\n", $g_ydist[1] * 1.0 / $g_ydist[0], $g_ydist[0], $g_ydist[1]);
    printf("Avg stalls between yields %f (total %d)\n", $g_ydist[6] * 1.0 / $g_ydist[0], $g_ydist[6]) if $g_ydist[6];
    printf("Max distance %d in %s offset %X\n", $g_ymax_dist[0], $g_ymax_dist[1], $g_ymax_dist[2]) if ( $g_ymax_dist[0] );
    if ( scalar(@g_ydist_stat) && YSTAT ) {
      require Statistics::Basic::StdDev;
      require Statistics::Basic::Median;
      printf(" median %f, stddev %f\n", Statistics::Basic::median(\@g_ydist_stat), Statistics::Basic::stddev(\@g_ydist_stat));
    }
    printf("Max stall %d in %s offset %X\n", $g_ymax_stall[0], $g_ymax_stall[1], $g_ymax_stall[2]) if ( $g_ymax_stall[0] );
    if ( scalar(@g_ystall_stat) && YSTAT ) {
      require Statistics::Basic::StdDev;
      require Statistics::Basic::Median;
      printf(" median %f, stddev %f\n", Statistics::Basic::median(\@g_ystall_stat), Statistics::Basic::stddev(\@g_ystall_stat));
    }
  }
}
dump_ins_stat() if defined($opt_S);
if ( defined $opt_T ) {
  next_srT();
  dump_cycls();
}
dump_swap_stat() if defined($opt_s);
if ( in_lmode() ) {
  dump_estat() if defined($opt_e);
  dump_lmode_stat();
}
dump_anns() if defined($opt_A);
dump_prof() if defined($opt_i);
# be good boy
close($g_ycsv) if defined($g_ycsv);