#!perl -w
# lame script to produce only non-zero instruction names factor from csv
use strict;
use warnings;
my $idx = 1;
my($str, %h);
while( $str = <> ) {
  chomp $str;
  next if ( $str =~ /^yield/ ); # skip field names
  my @ar = split /,/, $str;
  $h{$ar[$idx]}++;
}
printf("c(");
my @s;
foreach my $i ( sort { $a cmp $b } keys %h ) {
    push @s, sprintf("\"%s\"", $i);
}
printf("%s)\n", join(',', @s));