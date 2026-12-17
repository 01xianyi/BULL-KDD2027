"""Extract the Citation, Blog, and PubMed files used by DFT."""

from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    with ZipFile(ROOT / "BULL_datasets.zip") as archive:
        for member in archive.infolist():
            # The original archive uses Windows paths, even on Linux.
            member.filename = member.filename.replace("\\", "/")
            path = Path(member.filename)
            is_mat = path.parent == Path("data") and path.suffix == ".mat"
            if is_mat or member.filename.startswith("data/pubmed/"):
                archive.extract(member, ROOT)
