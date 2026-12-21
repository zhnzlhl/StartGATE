"""Transcript mapping for the 93 bp coding windows."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_REPO_ROOT))
from bisect import bisect_right


COMPLEMENT = str.maketrans('ACGTRYKMSWBDHVN', 'TGCAYRMKSWVHDBN')


STOPS = {'TAA', 'TAG', 'TGA'}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def reverse_complement(sequence):
    return sequence.upper().translate(COMPLEMENT)[::-1]


class Transcript:
    @classmethod
    def from_model(cls, transcript_id, model, fetch):
        self = cls()
        self.transcript_id = transcript_id
        self.chrom = model['chrom']
        self.strand = model['strand']
        require(self.strand in ('+', '-'), 'invalid_strand')
        self.tags = set(model.get('tags', []))
        exons = sorted({(a,b) for a,b,_ in model['exon']})
        require(bool(exons), 'missing_exons')
        require(all(a <= b for a,b in exons), 'invalid_exon')
        require(all(a[1] < b[0] for a,b in zip(exons,exons[1:])), 'overlapping_exons')
        self.exons = list(reversed(exons)) if self.strand == '-' else exons
        self.offsets = []
        pieces = []
        used = 0
        for a,b in self.exons:
            self.offsets.append(used)
            piece = fetch(self.chrom,a,b).upper()
            require(len(piece) == b-a+1, 'fasta_exon_length_mismatch')
            pieces.append(piece if self.strand == '+' else reverse_complement(piece))
            used += len(piece)
        self.sequence = ''.join(pieces)
        cds = []
        for a,b,phase in model['CDS']:
            lo,hi = sorted((self.transcript_index(a),self.transcript_index(b)))
            require(hi-lo == b-a, 'CDS_interval_not_exonic')
            cds.append((lo,hi,phase))
        cds.sort()
        require(bool(cds), 'missing_CDS')
        require(all(a[1]+1 == b[0] for a,b in zip(cds,cds[1:])), 'discontinuous_CDS')
        used = 0
        for lo,hi,phase in cds:
            require(str(phase) in ('0','1','2') and int(phase) == (-used)%3, 'CDS_phase_mismatch')
            used += hi-lo+1
        self.cds_length = used
        self.cds_start = cds[0][0]
        self.cds_end = cds[-1][1]+1
        start = sorted(self.transcript_index(p) for a,b,_ in model['start_codon'] for p in range(a,b+1))
        require(start == list(range(self.cds_start,self.cds_start+3)), 'start_codon_coordinates')
        require(self.sequence[self.cds_start:self.cds_start+3] == 'ATG', 'non_ATG_start')
        self.end_complete = 'cds_end_NF' not in self.tags
        self.stop_indices = set(self.transcript_index(p) for a,b,_ in model['stop_codon'] for p in range(a,b+1))
        # Some annotations include the stop in CDS; it still never becomes an amino-acid token.
        if self.end_complete and self.sequence[self.cds_end-3:self.cds_end] in STOPS:
            self.cds_end -= 3
        require(self.cds_end >= self.cds_start+3, 'empty_coding_prefix')
        return self

    def transcript_index(self, genomic_position):
        for (a,b),offset in zip(self.exons,self.offsets):
            if a <= genomic_position <= b:
                return offset + (genomic_position-a if self.strand == '+' else b-genomic_position)
        raise ValueError('genomic_position_outside_transcript_exons')

    def genomic_position(self, transcript_index):
        if not 0 <= transcript_index < len(self.sequence):
            return None
        j = bisect_right(self.offsets,transcript_index)-1
        a,b = self.exons[j]
        distance = transcript_index-self.offsets[j]
        return a+distance if self.strand == '+' else b-distance

    def region(self, index):
        if not 0 <= index < len(self.sequence):
            return 'missing_transcript_context'
        if index < self.cds_start:
            return 'five_prime_utr'
        if index < self.cds_start+3:
            return 'start_codon'
        if index < self.cds_end:
            return 'cds'
        if index in self.stop_indices:
            return 'stop_codon'
        return 'three_prime_utr' if self.end_complete else 'unresolved_coding_end'
