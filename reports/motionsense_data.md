# MotionSense data audit

## Source

- official repository: https://github.com/mmalekzadeh/motion-sense
- audited commit: `261cb0d60611a049ab38127738e42cc510ed50f4`
- archive: `A_DeviceMotion_data.zip`
- archive bytes: `73,696,396`
- SHA256: `bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285`
- license: MIT

The raw dataset and prepared archive remain outside Git.

## Parsed data

- 24 subjects;
- 360 official activity-trial CSV files;
- 6 activities;
- 50 Hz sampling;
- 128 samples per window and 64-sample stride;
- 21,539 total windows;
- 9 model channels: user acceleration, gravity and rotation rate.

All seven subject roles contain all six classes. Subject overlap across roles:
none. Exact cross-role 64-sample block matches: none.

## Reproducibility

A second preparation to an independent output directory produced the identical
`windows.npz` SHA256:

```text
053ca01734ec26aebf33e49fb8653a8ba2548af731c51326e0fe4ead7bbc2eb8
```

Evidence: `reports/motionsense_prepare.log`,
`reports/motionsense_repeat.log`, `reports/motionsense_inspect.log`.

The overlap audit is an exact-content diagnostic. It does not make the
overlapping time windows IID.
