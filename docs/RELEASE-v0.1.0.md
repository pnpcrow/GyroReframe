## GyroReframe v0.1.0 · Windows x64 첫 공개판

Insta360 X3·X4·X5로 촬영한 360° 영상을 PC에서 열어 직접 앵글을 정하고, 선택한 구간을 일반 영상으로 저장할 수 있습니다.

### 설치

1. 아래 **Assets**에서 **`GyroReframe-v0.1.0-windows-x64.zip`**을 다운로드해 쓰기 가능한 폴더에 압축을 풉니다. 코드 서명이 없는 빌드입니다. 같은 이름의 `.sha256` 파일로 무결성을 확인할 수 있습니다.
2. **`Setup-FFmpeg.cmd`**를 한 번 실행합니다. FFmpeg와 FFprobe 9.0.2를 별도로 내려받아 검증합니다. 이미 두 프로그램이 PATH에 있다면 이 단계는 생략할 수 있습니다.
3. **`gyro-reframe.exe`**를 실행하고 INSV를 끌어 놓습니다. `F1`로 단축키를 볼 수 있습니다.

[그림과 함께 보는 첫 5초 편집](https://github.com/pnpcrow/GyroReframe/blob/v0.1.0/README.md) · [개발 문서](https://github.com/pnpcrow/GyroReframe/blob/v0.1.0/docs/development.md) · [문제 제보](https://github.com/pnpcrow/GyroReframe/issues)

### 주요 기능

- 두 어안 영상 스티칭, 자이로·가속도 기반 수평 보정, 렌즈커버와 광학 프로필 선택
- 360° 원본과 출력 비교, 가로·세로·정사각형 구도, 키프레임과 실시간 앵글 녹화
- 출력 밖의 대상 클릭, 영역 지정, 화면 안의 배치 조절과 가림 뒤 근거리 재탐색
- 프로젝트 저장과 복원, 구간별 H.264·H.265·ProRes 출력, 원본 오디오 유지
- YOLOX·YouTuReID 모델, ONNX Runtime과 DirectML 포함

### 사용 전에 확인할 점

X5 프리미엄 커버 보정은 원본에 필요한 곡선이 있는 경우에 적용됩니다. 가까운 물체의 이음새, 긴 가림 뒤의 추적, 고해상도 실시간 재생은 촬영 조건과 하드웨어에 따라 달라집니다. 짧은 구간부터 재생·출력해 확인하세요. 이 릴리스에는 예제 영상과 실사 캡처가 들어 있지 않습니다.
