# Third-party notices

## RustSTARE integration

The STARE backend imports the separately distributed
[`ruststare` bindings](https://github.com/SpatioTemporal/RustSTARE), which are
licensed under `GPL-2.0-only`. They are not included in this repository.
This project's MIT license covers its own code, not RustSTARE. Distribution
of a combined work must comply with the applicable GPL terms; separate
repositories or installation steps do not by themselves establish that a
combination is exempt.

## STAREPandas

The distinct-value filtering approach in `virtual_swath_index/spans.py` was
inspired by
[STAREPandas `speedy_subset`](https://github.com/SpatioTemporal/STAREPandas/blob/ab50ce7fc08cf2ec9af3353a15ac5c586e1a9109/starepandas/tools/spatial_conversions.py#L557).
The following is the license distributed with that project:

Copyright (c) 2018 The Python Packaging Authority

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
