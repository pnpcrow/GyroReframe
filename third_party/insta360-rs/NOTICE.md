The seven numeric physical-curve coefficient arrays and model/accessory mapping in
src/optics.rs were selected from OpenSpeleo/insta360-rs, commit
7dd9b3ee7b6e54d6fc955b2eb40bcb3ade238e7e:
https://github.com/OpenSpeleo/insta360-rs

Copyright 2026, Underwater Speleological and Archaeological Heritage Institute.
Licensed under the Apache License, Version 2.0. See LICENSE.md.

GyroReframe modifications: new bounded polynomial inverse, accessory-to-reference
angle composition, interpolation lookup table, model selection and tests. These
generic curves are not per-camera measured calibrations. X3 assumes the HongJing
supplier family. No curve is available for the X5 Premium guard in this source.

The default build enables
these numeric curves through the existing legacy-guard-curves feature. Builds
can omit them with --no-default-features (and select gpu separately if desired).
Matching reference/selected covers bypass the additional map to preserve the
recorded profile's full angular domain and avoid double correction.

No SDK/Studio resources, bundles, binaries, models, or vendor assets from the
upstream data crates are copied or embedded in GyroReframe. The upstream project
notice is preserved in NOTICE.upstream.md for attribution and provenance context.

insta360-rs and GyroReframe are independent projects and are not affiliated with or
endorsed by Insta360. Insta360 is a trademark of its respective owner.
