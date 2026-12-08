# MotionSense confirmation protocol

## Official source

- repository: https://github.com/mmalekzadeh/motion-sense
- commit: `261cb0d60611a049ab38127738e42cc510ed50f4`
- archive: `A_DeviceMotion_data.zip`
- SHA256: `bc632abddbb1e92db31daa7b740710bc8f756f90febe385e6f1dc32ff8d92285`
- license: MIT

The raw dataset stays outside Git.

## Sensors and windows

MotionSense is sampled at 50 Hz. A window is 128 consecutive samples, or 2.56
seconds, with a stride of 64 samples. Files are never bridged across row-index
discontinuities.

The nine model channels are:

- `userAcceleration.{x,y,z}`;
- `gravity.{x,y,z}`;
- `rotationRate.{x,y,z}`.

The orientation-attitude channels are retained in the source archive but not
used by the model.

Activity labels are fixed in this order:

```text
downstairs, upstairs, walking, jogging, sitting, standing
```

## Seven subject roles

The subject split is fixed before model or test evaluation:

| Role | Subjects |
|---|---|
| train | 2, 3, 5, 9, 12, 14, 15, 22, 23 |
| router-fit | 8, 18 |
| pilot | 7, 24 |
| model-select | 4, 11 |
| CP calibration | 1, 21 |
| CIC calibration | 6, 13 |
| test | 10, 16, 17, 19, 20 |

No subject crosses roles. Preprocessing occurs after this split and its
normalization statistics come from the nine training subjects only.

## Staging

The first run is a seed-42 end-to-end smoke. Five seeds are allowed only after
the data, freeze, CIC and artifact checks pass. Test results are not used to
change the role split, target, cost-weight grid or CIC threshold sequence.
