import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from pathlib import Path


def reverse_complement(sequence):
    return sequence.upper().translate(str.maketrans('ACGTRYKMSWBDHVN', 'TGCAYRMKSWVHDBN'))[::-1]


class Fasta:
    def __init__(self, path):
        with Path(str(path) + '.fai').open() as index:
            self.index = {fields[0]: tuple(map(int, fields[1:5]))
                          for fields in (line.split() for line in index)}
        self.handle = Path(path).open('rb')

    def fetch(self, chrom, start, end):
        length, offset, bases, width = self.index[chrom]
        if not 1 <= start <= end <= length:
            raise ValueError('Invalid indexed FASTA range')
        first = start - 1
        last = end - 1
        begin = offset + (first // bases) * width + first % bases
        stop = offset + (last // bases) * width + last % bases + 1
        self.handle.seek(begin)
        return b''.join(self.handle.read(stop - begin).split()).decode('ascii').upper()
