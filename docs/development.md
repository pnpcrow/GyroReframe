# GyroReframe 개발 안내

[사용법으로 돌아가기](../README.md) · [v0.1.0 변경 사항](RELEASE-v0.1.0.md)

## 빌드와 실행

기준 환경은 Windows x64, Rust stable 1.98.1(MSVC), C++ Build Tools, Windows SDK입니다. 빌드는 Cargo.lock을 따릅니다. 아래 명령은 저장소 루트에서 실행합니다.

```powershell
.\scripts\setup-ffmpeg.ps1
.\scripts\setup-tracking-models.ps1 -Provider DirectML
cargo run --locked --release
```

- FFmpeg 설치기는 Gyan의 [9.0.2 essentials 빌드](https://github.com/GyanD/codexffmpeg/releases/tag/9.0.2)와 두 실행 파일의 SHA-256을 고정합니다. 이미 설치되어 있다면 PATH나 환경 변수로 지정할 수도 있습니다.
- 추적 설치기는 OpenCV Zoo의 YOLOX·YouTuReID와 ONNX Runtime 1.24.3을 검증합니다. Windows DirectML 1.15.4와 CPU 폴더를 함께 준비합니다. CPU만 사용할 경우 `-Provider CPU`를 지정합니다. 모델과 런타임은 클릭 추적을 시작할 때 로드합니다.
- `$env:GYROREFRAME_HWACCEL = "none"`으로 하드웨어 디코딩을 끌 수 있습니다. `GYROREFRAME_DECODE_THREADS`는 1~64, 기본 4입니다. 디코딩, wgpu 렌더링, 모델 추론은 서로 다른 작업입니다.
- `cargo run --release --locked --no-default-features --features gpu`는 범용 렌즈커버 곡선을 제외하고 GPU 렌더러를 사용합니다. GPU 초기화에 실패하면 CPU 렌더러를 사용합니다.

## 명령줄

배포 폴더에서 실행하는 예시입니다. 원본 파일은 직접 준비하세요. 프로젝트와 출력은 새 이름을 사용하세요.

```powershell
$app = ".\gyro-reframe.exe"
& $app inspect ".\source.insv" --json
& $app new ".\source.insv" ".\edit.gyro"
& $app ".\edit.gyro"
& $app frame ".\edit.gyro" ".\preview.png" 2
& $app export ".\edit.gyro" ".\result.mp4"
```

`new`는 자동 감지합니다. 레이아웃을 명시하려면 프로젝트 이름 뒤에 `tracks`(두 트랙), `dual`(좌우 어안), `equirect`(펼친 파노라마), 또는 `files`와 두 번째 원본 경로를 넣습니다. `frame`의 마지막 인자는 원본 기준 초입니다. 인코딩 코덱은 프로젝트의 출력 설정을 따릅니다. ProRes는 MOV를 지정하세요.

광선 방향과 렌즈 픽셀을 측정한 세션은 `calibrate session.json profile.json report.json`으로 보정합니다. 소스의 `research/tools/generate_calibration_fixture.py`는 형식을 시험하는 합성 자료를 만듭니다. 실측 카메라 보정에는 해당 기기에서 측정한 세션을 사용하세요.

## 코드를 읽는 순서

| 영역 | 소스 경로 | 역할 |
| --- | --- | --- |
| 가져오기 | `src/import.rs`, `src/telemetry.rs` | 트랙·짝 파일 판별, INSV 트레일러, 자이로·가속도와 노출 시각 |
| 광학과 안정화 | `src/optics.rs`, `src/optics/embedded.rs`, `src/calibration.rs` | 등거리·Mei 투영, 커버별 곡선, 실측 보정 |
| 화면과 렌더링 | `src/render.rs`, `src/gpu.rs`, `src/shaders/reframe.wgsl` | CPU·GPU 레이 변환, 두 렌즈 경계 혼합 |
| 추적 | `src/detection.rs`, `src/object_tracking.rs`, `src/tracking.rs` | 검출, 외형 비교, 구면 방향과 영역 추적 |
| 편집 | `src/app/`, `src/editing.rs`, `src/model.rs` | UI, 녹화, 시간별 앵글 및 수평 모드, 프로젝트 JSON |
| 출력 | `src/media.rs`, `src/enhancement.rs` | FFmpeg 파이프, 구간 오디오와 인코딩 |

## 검증

```powershell
cargo fmt --all -- --check
cargo test --locked --no-default-features
cargo test --locked --lib --bins
cargo clippy --locked --all-targets --all-features -- -D warnings
```

실제 출력 시험에는 FFmpeg와 FFprobe가 필요합니다. 별도 표본이 있어야 하는 시험은 기본적으로 건너뜁니다. 전체 회귀는 `cargo test --locked --all-targets -- --include-ignored --test-threads=2`로 실행합니다. 일부 시험은 개발 당시의 특정 촬영 모드·구간·물체를 가정합니다.

| 선택 실행 환경 변수 | 필요한 입력 |
| --- | --- |
| `GYROREFRAME_TEST_INSV`, `GYROREFRAME_TEST_AUDIO_FILE` | 듀얼 트랙 X4 INSV와 오디오가 있는 영상 |
| `GYROREFRAME_TEST_X3`, `GYROREFRAME_TEST_X5` | 원래 이름의 X3 짝 파일 중 첫 파일, 내장 프로필이 있는 X5 원본 |
| `GYROREFRAME_DETECTOR_TEST_IMAGE` | 로컬에서 준비한 검출 대상이 있는 프레임 |
| `GYRO_REFRAME_REQUIRE_GPU=1` | GPU가 필요한 검사를 필수로 실행 |

`workspace-smoke input.gyro new-directory 1280 720`은 숨긴 네이티브 창에 입력 이벤트를 보내고 화면과 상태를 새 폴더에 기록합니다. 화면 캡처, 모델 검출 결과, 파일 경로를 포함할 수 있으므로 결과는 로컬 `test-output/` 아래에만 보관하세요. 공개 예시는 SVG로 직접 작성합니다.

## Windows 배포본 만들기

Windows x64에서 두 설치 단계를 실행하고 Python 3.11 이상과 Rust 문서 구성요소를 준비합니다. `rustup component add rust-docs`로 문서가 있는지 확인할 수 있습니다. `scripts/collect-notices.py`는 Windows 의존성·글꼴·표준 라이브러리 고지를 모으며, 누락된 원문은 고정된 소스 리비전에서 읽습니다.

```powershell
.\scripts\package-windows.ps1
```

새 `dist/GyroReframe-v0.1.0-windows-x64/` 폴더와 ZIP, SHA-256 파일을 생성합니다. 같은 경로가 이미 있다면 `-OutputDirectory`로 새 경로를 지정합니다. 모델·런타임 해시, 배포 문서 목록, 빌드 경로 치환을 점검하며 FFmpeg 바이너리는 제외합니다. 배포본의 첫 사용 때 `Setup-FFmpeg.cmd`로 별도 설치합니다.

## 출처와 범위

- [GyroView](https://github.com/bubo-squared/GyroView/tree/ae5c22b155ab4ec9c28d141e61340ca2d6f94994)의 360° 재생, INSV 처리와 센서 보정을 참고했습니다. [MIT 고지](../licenses/GyroView-MIT.txt)를 보존했습니다.
- [telemetry-parser](https://github.com/AdrianEddy/telemetry-parser/tree/bf8924f4db2c7f7ffe52d5f79e51f32623906b71)는 센서 레코드와 메타데이터 해석을 비교하는 데 사용했습니다.
- [insta360-rs의 광학 수치](https://github.com/OpenSpeleo/insta360-rs/blob/7dd9b3ee7b6e54d6fc955b2eb40bcb3ade238e7e/src-rust/profile/curves.rs)는 SDK 분석에서 복원한 공개 범용 곡선입니다. [출처와 변경 고지](../third_party/insta360-rs/NOTICE.md)를 함께 제공합니다. Insta360 SDK DLL과 Studio 자산은 포함하지 않습니다.
- [X5 파일 형식 조사](https://github.com/Schabo/orbis-reframe/blob/e72073ecb55b3ad0d88b317c7275dabae91661a7/docs/formats/insta360-x5.md)를 참고해 field 145의 기본 프로필과 표준 `ProtectorA` 또는 프리미엄 `ProtectorS` 쌍을 읽습니다. 커버 종류를 추정하거나 곡선이 없는 조합을 대체하지 않습니다.
- [모델 출처와 검증값](../third_party/object-models/MODEL_SOURCES.json), [라이선스 안내](../third_party/object-models/NOTICE.md)를 확인하세요. 모델 외형 점수는 개인 신원 확인에 사용할 수 없습니다.
