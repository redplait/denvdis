#!perl -w
# script to ckeck couple of hyphoses
# 1) from ycor_ck.R - yields occurs on some threshold specific for each instruction
# 2) yields occurs on first instruction of block of the same instructions
use strict;
use warnings;
use Getopt::Std;

# options
use vars qw/$opt_p/;

sub usage()
{
  print STDERR<<EOF;
Usage: $0 [options] latency.file
 Options:
  -p generate pm
EOF
  exit(8);
}

# globals
# total of yields, prev state
my($g_ty, @g_prev);
# hash, keys is instruction name, value is array where
# 0 - line number, 1 - max stall for yield NO, 2 - min stall for yield Y, 3 - yield count, 4 - total count of this instruction
my %g_ins;

my $state = getopts("pr");
usage() if ( !$state );


my $ln = 0;
while( my $str = <> ) {
  chomp $str;
  next if ( !$ln++ || $str =~ /^yield/ );
  my @state = ( split /,/, $str );
  my $name = $state[1];
  if ( $state[0] ) { # yield Y
    $g_ty++;
    if ( exists $g_ins{ $name } ) {
      my $ar = $g_ins{ $name };
      $ar->[3]++;
      $ar->[4]++;
# printf("%s %d %d\n", $name, $ar->[2], $state[5]) if ( $name eq 'R2UR' );
      $ar->[2] = $state[5] if ( $state[5] < $ar->[2] );
    } else {
      $g_ins{ $name } = [ $ln, 0, $state[5], 1, 1 ];
    }
  } else { # yield N
    if ( exists $g_ins{ $name } ) {
      my $ar = $g_ins{ $name };
      $ar->[4]++;
      $ar->[1] = $state[5] if ( $state[5] > $ar->[1] );
    } else {
      $g_ins{ $name } = [ $ln, $state[5], 15, 0, 1 ];
    }
  }
  @g_prev = @state;
}

# second pass
my $succ = 0;
printf("total yields: %d\n", $g_ty) unless defined($opt_p);
foreach my $i ( sort { $a cmp $b } keys %g_ins ) {
  my $ar = $g_ins{ $i };
  next unless $ar->[3];
  if ( $ar->[3] == $ar->[4] ) {
    $succ += $ar->[3];
    if ( defined $opt_p ) {
      printf("'%s' => 0,\n", $i);
    } else {
      printf("always %s\n", $i);
    }
    next;
  }
  if ( $ar->[1] < $ar->[2] ) {
    if ( defined $opt_p ) {
      printf("'%s' => %d,\n", $i, $ar->[2]);
    } else {
      printf("%s: %d - %d (%d yelds %d items)\n", $i, $ar->[1], $ar->[2], $ar->[3], $ar->[4]);
    }
    $succ += $ar->[3];
  } elsif ( $ar->[1] == $ar->[2] ) {
    if ( defined $opt_p ) {
      printf("'%s' => %d,\n", $i, $ar->[2]);
    } else {
      printf("= %s: %d - %d (%d yelds %d items)\n", $i, $ar->[1], $ar->[2], $ar->[3], $ar->[4]);
    }
    $succ += $ar->[3];
  } else {
    printf("bad %s: %d - %d\n", $i, $ar->[1], $ar->[2]);
  }
}
# stat
unless( defined $opt_p ) {
  printf("succ %d %f\n", $succ, 1.0 * $succ / $g_ty);
}