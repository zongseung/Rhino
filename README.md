# exo-custom-agent

Mac mini 세 대에서 EXO v1.0.71과 NVIDIA Nemotron Labs Cascade 3 30B A3B 4bit를 실행하고, Mac mini A의 Rust 게이트웨이로 OpenCode 요청을 받는다. 맥북에서는 코드를 개발하고 OpenCode를 실행한다. 게이트웨이를 바꿔도 추론 노드를 다시 시작할 필요가 없다. 그림도 읽는 Qwen4 35B A3B는 [별도 EXO](#qwen4)로 실행한다.

```text
MacBook     OpenCode
               │ private network
Mac mini A     └→ Rust gateway :8787/v1 → EXO :52425/v1
                                             B → A → C · MLX / Metal
```

## Mac mini A에서 게이트웨이 실행

Docker와 Rust가 필요 없다. A의 저장소 루트에서 A의 사설망 주소를 지정해 실행한다. 스크립트가 GitHub Actions에서 테스트한 [macOS ARM64 실행 파일](https://github.com/zongseung/exo-custom-agent/releases/latest)을 받아 SHA-256을 확인하고, 지정한 주소에서만 요청을 받는다.

```sh
./scripts/macmini.sh start YOUR-PRIVATE-A-ADDRESS
```

그다음 맥북 OpenCode 설정에서 EXO 공급자의 baseURL을 `http://YOUR-PRIVATE-A-ADDRESS:8787/v1`로 바꾼다. 52425로 직접 연결하면 도구 결과를 줄이지 않고 동시 요청도 제한하지 않는다.

같은 설정 파일의 `agent`에 `"title": {"disable": true}`도 추가한다. 게이트웨이는 한 번에 한 건만 생성하므로, 자동 제목 생성을 켜 두면 새 대화의 첫 답변이 제목이 완성될 때까지 기다린다. [opencode](opencode)의 예제에는 이미 적용되어 있다.

| 명령 | 동작 |
|---|---|
| `./scripts/macmini.sh start` | 최신 버전을 받아 다시 시작. 주소는 처음 지정한 값을 쓴다. |
| `./scripts/macmini.sh check` | 게이트웨이와 EXO 모델 목록 확인 |
| `./scripts/macmini.sh stop` | 게이트웨이만 중지. EXO는 계속 실행된다. |

A를 재부팅하면 EXO와 게이트웨이를 다시 시작해야 한다. 오류 원인은 `gateway.log`에 기록된다. 게이트웨이에는 로그인 기능이 없으므로 신뢰하는 사설망에서만 사용한다.

## 맥북에서 게이트웨이 실행 (선택)

게이트웨이를 개발하거나 A에 설치하지 않을 때 사용한다. Apple Silicon 맥북에 Docker Desktop과 Git이 필요하다. 아래 예시의 주소를 사설망에서 연결 가능한 Mac mini A의 주소로 교체한다. 끝에 /v1을 붙이지 않는다.

```sh
git clone https://github.com/zongseung/exo-custom-agent.git
cd exo-custom-agent
export EXO_ORIGIN=http://YOUR-PRIVATE-EXO-HOST:52425
./scripts/macbook.sh start
```

기본 실행은 GitHub Actions에서 테스트한 [GHCR 이미지](https://github.com/zongseung/exo-custom-agent/pkgs/container/nemotron-agent)를 받는다. 모델과 MLX는 내려받지 않는다. 공개 모델의 tokenizer.json만 내려받아 SHA-256을 확인하고 읽기 전용으로 연결한다. Docker 포트는 127.0.0.1에만 공개한다. 실제 주소를 저장하려면 저장소 루트에 Git이 무시하는 .env 파일을 만들고 EXO_ORIGIN 값을 기록한다. 터미널에 export한 값은 .env보다 우선한다.

| 명령 | 동작 |
|---|---|
| `./scripts/macbook.sh check` | 로컬 상태와 사설 EXO 모델 목록 확인 |
| `./scripts/macbook.sh stop` | 맥북 게이트웨이만 중지 |
| `./scripts/macbook.sh dev` | 터미널에 EXO_ORIGIN을 export한 뒤 로컬 Cargo로 실행. 먼저 같은 포트의 컨테이너를 중지한다. |
| `./scripts/macbook.sh build` | 맥북의 현재 코드로 개발용 Docker 이미지 빌드 및 실행 |
| `cargo test --locked --manifest-path backend/Cargo.toml` | 맥북 Rust 단위 테스트 |

OpenCode CLI를 사용하는 경우 작업할 프로젝트 폴더에서 `~/Developer/exo-custom-agent/scripts/opencode-gateway.sh`를 실행한다. 설치 위치가 다르면 경로를 조정한다. 이 명령은 해당 프로세스에만 설정 파일을 지정한다. 데스크톱 앱에서는 기존 EXO 공급자의 baseURL을 `http://127.0.0.1:8787/v1`로 설정한다. 기존에 52425로 직접 연결하던 클라이언트는 주소를 변경하기 전까지 게이트웨이를 거치지 않는다.

## 실행 경계

- [Rust 게이트웨이](backend/src/main.rs)는 GET /healthz, GET /v1/models, POST /v1/chat/completions만 제공한다. 서버 관리 API와 클라이언트 인증 헤더는 전달하지 않는다. 게이트웨이별로 한 번에 생성 한 건만 허용한다. 추가 요청에는 HTTP 429를 반환하고 대기열에 저장하지 않는다. 연결을 닫으면 진행 중인 스트림도 해제한다. 요청 본문은 최대 16 MiB다.
- [요청 처리](backend/src/policy.rs)는 고유한 도구 이름 정렬, 동일 요청의 긴 스킬 중복 축소, 2,048토큰 요약 상한, Rust BM25 검색과 도구 결과 제한을 담당한다. 셸 출력에는 [Codex의 Rust 함수](token-budget/vendor/codex/ORIGIN)를 재사용한다. [Claude Code의 캐시 문서](https://code.claude.com/docs/en/prompt-caching)는 설계 참고 자료다.
- [추론 노드](overlay/src/exo/worker/engines/mlx/cache.py)는 모델, 템플릿, KV 캐시와 SSM 상태, 토큰 단위 반복 감지와 취소를 담당한다. 캐시는 검증된 공통 토큰 안에서 지침 끝, 마지막 질문 전, 생성 직전 상태를 우선해 최대 세 지점을 저장한다. 짧은 요청 하나가 긴 캐시를 밀어내는 현상도 완화한다.

## 배포

[워크플로](.github/workflows/gateway.yml)는 main에 백엔드 관련 변경이 올라오면 GitHub 호스팅 ARM64에서 테스트하고, 모의 EXO로 스트리밍과 취소를 확인한 후에만 배포한다. Linux 이미지는 GHCR에 커밋 SHA와 latest 태그로, Mac mini용 실행 파일은 GitHub Releases에 올린다. 모든 커밋이 배포되지는 않는다. 특정 빌드로 고정하려면 NEMOTRON_IMAGE에 `ghcr.io/zongseung/nemotron-agent@sha256:다이제스트`를 지정한 뒤 start를 실행한다. 로컬 소스는 이미지에 마운트되지 않는다.

## 구성

| 경로 | 용도 |
|---|---|
| [qwen4](qwen4) | Qwen4용 EXO 패치와 설치 및 실행 스크립트 |
| [overlay/src/exo](overlay/src/exo) | EXO의 수정 및 신규 Python 파일 12개 |
| [upstream.json](upstream.json) | 적용할 EXO 태그와 변경 대상 원본 파일의 SHA-256 |
| [token-budget](token-budget) | 게이트웨이가 쓰는 Rust 토큰 제한과 검색 |
| [opencode](opencode) | OpenCode 1.x 및 2.x용 EXO 설정 예제 |
| [cluster.py](cluster.py) | Mac A가 B와 C 사이를 연결하는 3노드 실행기 |
| [tests](tests) | 오프라인 회귀 테스트와 선택적 로컬 서버 검증 |

## Mac mini 노드 준비

이 프로젝트는 기존 EXO/MLX 실행 환경에 적용하는 소스 패키지다. 모델 가중치, 파이썬 배포본, 컴파일된 바이너리, SSH 키, 실제 IP와 대화 데이터를 포함하지 않는다. 세 노드 모두 같은 소스와 모델을 준비한다.

테스트 환경은 macOS Apple Silicon, Python 3.13, MLX 0.31.2, mlx-lm 0.31.3, Transformers 5.3.0이다. EXO의 Python 의존성, 네이티브 exo_pyo3_bindings, 대시보드가 필요하다. 기본 추론 설치에 Cargo와 Docker는 필요하지 않다. 소스 기준은 [EXO v1.0.71](https://github.com/exo-explore/exo/tree/v1.0.71)이다.

1. 기존 실행 환경의 Python을 `native/py/bin/python3.13`에 두고 Python 의존성을 `native/lm`, `native/early`, `native/base`에서 읽을 수 있도록 한다. 기존 환경을 연결할 때는 개별 폴더를 연결하고 실행 중인 EXO 소스와 빌드 출력은 분리한다.
2. [Cascade 3 4bit](https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit) 가중치를 각 노드의 `~/.exo/models/mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`에 준비한다.
3. 각 노드의 저장소 루트에서 아래 명령을 실행한다. 준비 스크립트는 대상 원본을 검증하고 새 디렉터리만 생성한다.

```sh
git clone --depth 1 --branch v1.0.71 https://github.com/exo-explore/exo.git ../exo-1.0.71
python3 scripts/prepare.py ../exo-1.0.71
./scripts/test.sh
```

## 세 노드 연결

각 노드의 홈 디렉터리에 저장소를 `Nemotron-agent`라는 폴더 이름으로 둔다. 실행기가 이 경로를 사용한다. 세 노드에서 같은 고유 클러스터 식별자를 한 줄로 적은 `namespace` 파일을 준비한다. A에서 `ssh.conf.example`을 `ssh.conf`로 복사한 뒤 B와 C의 실제 주소와 사용자, A의 각 링크에 대응하는 BindAddress를 지정한다. SSH 호스트 키와 비대화형 접속은 미리 확인한다. 이 실행기는 전용 링크 두 개와 SSH 포트 포워딩을 전제로 한다.

```sh
python3 cluster.py --start
python3 cluster.py
./scripts/cache-check.command
```

실행기는 B → A → C 순으로 52개 레이어를 나눠 처리한다. 시작 시 여유 메모리에 따라 분배가 달라진다. `--preview`는 실행 중인 API에서 현재 여유 메모리로 새 배치안을 계산한다. 이미 로딩된 모델의 실제 분배는 `/state`에서 확인한다.

API는 52425번 포트에 바인딩된다. 신뢰하는 사설망으로 접근을 제한한다. 설정 예제의 local 값은 클라이언트 자리표시자이며 서버 접근을 보호하지 않는다. 공개 인터넷에 그대로 노출하지 않는다.

## Qwen4

Qwen4 35B A3B는 Cascade용 EXO v1.0.71에서 실행되지 않는다. [패치](qwen4/exo.patch)는 EXO의 2026년 11월 6일 커밋에 Qwen4의 모델 이름, mlx-lm 가중치 형식, 생각 강도와 그림 입력을 추가한다. 작은 모델의 계산과 3분할, 실제 그림 가중치는 맥북에서 [mlx-lm의 Qwen4 구현](https://github.com/ml-explore/mlx-lm/pull/2141)과 비교했다. 2026년 12월 25일 Mac mini 세 대에서 전체 모델로 글, 도구 호출, 그림 입력, 취소를 확인했다. B와 C 사이를 Wi-Fi로 연결한 상태에서 한 번씩 측정했다. 입력 7,647토큰의 첫 응답은 32초, 28,547토큰은 101초였고, 같은 문서에 질문만 바꾸면 7.8초였다. 생성 속도는 초당 약 13토큰이다. 약 4만 토큰에서는 16GB Mac의 GPU 메모리가 부족해 실패했다. 이후 패치에 [EXO의 분할 계산](https://github.com/exo-explore/exo/pull/2610)을 넣어, 맥북에서 잰 어텐션 한 층의 추가 메모리가 4만 2천 토큰에서 2.71GB에서 0.49GB로 줄었다.

세 대 모두에 Xcode 명령줄 도구가 필요하다. Cascade 실행기와 달리 A가 B와 C 사이를 중계하지 않으므로 각 Mac이 나머지 두 대의 52425번 포트에 직접 접속할 수 있어야 한다. B와 C 사이는 썬더볼트 케이블이 가장 빠르고, 없으면 같은 Wi-Fi를 쓴다. 세 대를 고리로 이으면 Thunderbolt Bridge가 네트워크를 마비시킬 수 있다. 케이블을 꽂기 전에 세 대 모두에서 `sudo networksetup -setnetworkserviceenabled "Thunderbolt Bridge" off`를 실행한다. 가중치 35GB는 A가 받고 `switch.sh`가 B와 C에 복사한다. 설치는 `qwen4` 폴더 안에만 하고 Cascade를 바꾸지 않는다.

```sh
./qwen4/exo.sh setup          # 세 대 모두
./qwen4/switch.sh qwen4       # A에서만. 가중치를 받아 복사한 뒤 Cascade를 끄고 Qwen4를 켠다
./qwen4/switch.sh cascade     # A에서만. 다시 Cascade로 돌아간다
```

저장소를 업데이트한 뒤 A에서 `git pull`과 `./qwen4/switch.sh qwen4`를 실행하면 세 대에 새 패치가 적용된다. 생각이 길어져 답을 못 쓰는 일을 막기 위해 mlx-vlm의 생각 한도를 연결했다. 생각이 요청한 최대 출력의 4분의 3에 이르면 끝내고 답을 쓴다. `switch.sh`는 실행 중인 Cascade에서 `ssh.conf` 위치를 찾고, B와 C의 `~/exo-custom-agent`를 사용한다. ssh로 켠 프로그램은 macOS가 로컬 네트워크 접근을 막을 수 있어 세 대 모두 터미널 창을 열어 켠다. 따라서 세 대에 로그인되어 있어야 하고, 열린 창은 닫지 않는다. 접근을 묻는 창이 뜨면 허용한다.

처음 쓴 `mlx-community/Qwen4-35B-A3B-4bit`에서는 한국어 답에 한자와 영어가 섞이고 `/$/$`를 끝없이 반복하는 일이 있었다. 모든 층을 똑같이 4비트로 줄인 파일이고, [같은 반복이 보고되어](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/discussions/2) 있다. 그래서 민감한 층을 8비트로 둔 [oQ4e](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp)로 바꿨다. 언어 섞임은 Qwen4 원본에도 있어 출력층 보정인 [Multilingual Fix](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA)를 함께 적용한다. 맥북에서 작은 모델로 새 파일 형식의 계산이 이전과 같고 보정이 정확히 더해지는 것을 확인했다. 전체 모델은 아직 Mac mini에서 확인하지 않았다.

Cascade와 같은 52425번 포트를 쓰므로 게이트웨이는 그대로 사용한다. OpenCode 모델 이름만 `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`로 바꾼다. EXO는 Qwen4의 3차원 그림 위치를 사용하지 않으므로 복잡한 그림에서 위치를 묻는 답은 부정확할 수 있다.

## OpenCode

설치된 버전에 맞게 [1.x 설정](opencode/exo-code.v1.json) 또는 [2.x 설정](opencode/exo-code.v2.json)의 EXO 공급자와 exo-code 에이전트를 기존 설정에 병합한다. baseURL은 사용하는 게이트웨이의 주소로 지정한다. 도구 검색은 허용하고 셸은 승인 요청으로 설정한다. 컨텍스트는 1,048,576토큰, 일반 입력 상한은 131,072토큰이다. 최대 컨텍스트 값이 가득 찬 상태의 메모리 적합성을 보장하지 않는다.

## 실측 및 확인

[합성 입력 실측](docs/cache-results.json)은 16GB Mac mini 세 대에서 조건당 한 번씩 기록했다. 2,951토큰 중 질문의 숫자만 바꾼 경우 2,816토큰을 재사용했고 첫 응답은 6.854초에서 1.174초로 줄었다. 같은 입력을 반복하면 0.457초였다. 입력 앞부분을 바꾸거나 캐시가 비어 있으면 여전히 약 7초가 걸렸다. 실제 프로젝트의 도구 실행과 답변 생성은 별도다.

`python3 tests/probe_cache.py`는 로컬 서버에 합성 요청 7건을 보낸다. `python3 tests/verify_output.py`는 서로 다른 답을 요구하는 요청 3건으로 복원 결과를 확인한다. 두 테스트 모두 유휴 상태를 점검하지만 기존 캐시가 교체될 수 있다. 읽기 전용 확인에는 `scripts/cache-check.command`를 사용한다.

[출처 및 라이선스](THIRD_PARTY.md)
