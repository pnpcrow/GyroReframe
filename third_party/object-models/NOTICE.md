# Object detection and person appearance models

The selected model artifacts are published by OpenCV Zoo at revision
`47534e27c9851bb1128ccc0102f1145e27f23f98`.

- YOLOX-s: `object_detection_yolox_2022nov.onnx`, from
  [models/object_detection_yolox](https://github.com/opencv/opencv_zoo/tree/47534e27c9851bb1128ccc0102f1145e27f23f98/models/object_detection_yolox).
  Its upstream LICENSE includes Copyright (c) 2021-2022 Megvii Inc. All rights reserved.
  OpenCV Zoo credits Sri Siddarth Chakaravarthy (Google Summer of Code 2022).
  The upstream directory declares all its files licensed under Apache License 2.0.

- YouTuReID: `person_reid_youtu_2021nov.onnx`, from
  [models/person_reid_youtureid](https://github.com/opencv/opencv_zoo/tree/47534e27c9851bb1128ccc0102f1145e27f23f98/models/person_reid_youtureid).
  OpenCV Zoo identifies Tencent Youtu Lab and ReID-Team as the model source.
  The upstream wrapper and demo carry Copyright (C) 2021, Shenzhen Institute of
  Artificial Intelligence and Robotics for Society, all rights reserved; third-party
  copyrights are property of their respective owners.
  The upstream directory declares all its files licensed under Apache License 2.0.

Each subdirectory preserves its exact upstream LICENSE. The copy of the YOLOX
README omits the sample image section. The original README links are recorded
in MODEL_SOURCES.json. Relative quantization links point to the pinned source.
No upstream NOTICE file was present in either model directory at the pinned revision; this
file records GyroReframe's source attribution and is not an invented upstream NOTICE.

`MODEL_SOURCES.json` records immutable source URLs, expected byte lengths and Git
LFS SHA256 values. Model binaries are acquired and verified by the installation
script and are not stored in this source directory. Preserve these licenses and
attributions with any distribution that includes the corresponding artifacts.

ONNX Runtime and DirectML are separate components with separate notices. Their
runtime archives and licenses must be preserved by the runtime installation and
packaging step. In particular, the Microsoft.AI.DirectML binary LICENSE.txt is
different from its MIT LICENSE-CODE.txt; do not describe all DirectML binaries as MIT.

Model output is an estimate. An object class, bounding box or appearance score
does not guarantee the identity of a person or object after occlusion.
