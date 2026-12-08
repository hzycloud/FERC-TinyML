"""Fetch and verify the publisher's CIC PDF without committing it."""
from pathlib import Path

from ferc_tinyml.data import download

URL='https://mdpi-res.com/d_attachment/stats/stats-09-00109/article_deploy/stats-09-00109.pdf'
SHA256='e8ae2c6e13cf1bee44aef53f03ae9a1e0e82fd1924e38d3c576c8d2bed6d4bd0'

path=download(URL,Path('data/raw/cic.pdf'),SHA256)
print(f'CIC source verified: {path} sha256={SHA256}')
