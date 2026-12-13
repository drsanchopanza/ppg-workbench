# Third-party notices

## MSPTDfast beat detector

`src/ppgwb/features/beats/msptdfast.py` is a Python port of
`msptdfastv2_beat_detector.m` from <https://github.com/peterhcharlton/ppg-beats>.

Reference: P. H. Charlton et al., "The MSPTDfast photoplethysmography beat detection
algorithm: design, benchmarking, and open-source distribution",
*Physiological Measurement* 46(3):035002, 2025.

```
MIT License – Copyright (c) 2024 Peter H. Charlton

Permission is hereby granted, free of charge, to any person obtaining a copy of this software
and associated documentation files (the "Software"), to deal in the Software without
restriction, including without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING
BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

Other files of the ppg-beats repository are under different licenses (including GPL).
Only the MIT-licensed beat detector was ported; ppg-beats itself is not vendored.

## Trademarks

"Hilo" and "Aktiia" are trademarks of their respective owner. They are used here only to
identify the hardware this software can read data from. This project is not affiliated with,
endorsed by, or supported by the manufacturer.
