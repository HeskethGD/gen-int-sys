$pdf_mode = 1;
$out_dir = 'build';
$aux_dir = 'build';
$pdflatex = 'pdflatex -synctex=1 %O %S';

use Fcntl qw(:flock);
use File::Path qw(make_path);
make_path('build');
our $supplementary_build_lock;
open($supplementary_build_lock, '>>', 'build/.latexmk.lock')
    or die "Cannot open supplementary build lock: $!";
flock($supplementary_build_lock, LOCK_EX)
    or die "Cannot acquire supplementary build lock: $!";
