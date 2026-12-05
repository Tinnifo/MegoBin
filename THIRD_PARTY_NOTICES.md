# Code and data from other projects

MegoBin is distributed under the MIT license (see `LICENSE`). Parts of it come from two other projects, which are under the MIT license as well. That license asks that the copyright notice and the license text travel with the code, so both are reproduced below.

## SemiBin

Source: <https://github.com/BigDataBiology/SemiBin>

These files are adapted from SemiBin's code. Each one names the SemiBin file it comes from in its first lines.

- `megobin/binners/semibin_2.py`
- `megobin/encoders/semibin_2.py`
- `megobin/features/feature_merge.py`
- `megobin/features/generate_abundance.py`
- `megobin/features/generate_kmers.py`
- `megobin/utils/SemiBin_utils.py`
- `megobin/utils/fasta.py`
- `megobin/utils/markers.py`
- `megobin/utils/naive_orffinder.py`
- `megobin/utils/orffinding.py`

These files are copied from SemiBin unchanged.

- `megobin/utils/marker.hmm`, the marker gene profiles (in SemiBin: `SemiBin/marker.hmm`)
- `tests/data/semibin_single_sample/input.fasta` and `input.sorted.bam` (in SemiBin: `test/single_sample_data/`)

```text
Copyright (c) 2020-2026 SemiBin Authors

Permission is hereby granted, free of charge, to any person
obtaining a copy of this software and associated documentation
files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use,
copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following
conditions:

The above copyright notice and this permission notice shall be
included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
OTHER DEALINGS IN THE SOFTWARE.
```

## python-atomicwrites

Source: <https://github.com/untitaker/python-atomicwrites>

`megobin/utils/atomicwrite.py` is taken from `atomicwrites/__init__.py`.

```text
Copyright (c) 2015-2016 Markus Unterwaditzer

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
