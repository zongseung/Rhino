# Nemotron-agent

맥북에서 Rust 게이트웨이를 개발하고 Mac mini 세 대에서 EXO v1.0.71과 NVIDIA Nemotron Labs Cascade 3 30B A3B 4bit를 실행한다. 맥북에서 코드를 바꾸거나 이미지를 교체해도 추론 노드를 다시 시작할 필요가 없다.

```text
MacBook     OpenCode → 127.0.0.1:8787/v1 → Rust gateway
                                             │ private network
Mac mini A                                   └── EXO :52425/v1
                                                  B → A → C · MLX / Metal
```

## 맥북에서 시작

Apple Silicon 맥북에 Docker Desktop과 Git이 필요하다. 아래 예시의 주소를 사설망에서 연결 가능한 Mac mini A의 주소로 교체한다. 끝에 /v1을 붙이지 않는다.

```sh
git clone https://github.com/zongseung/Nemotron-agent.git
cd Nemotron-agent
export EXO_ORIGIN=http://YOUR-PRIVATE-EXO-HOST:52425
./scripts/macbook.sh start
```

기본 실행은 GitHub Actions에서 테스트한 [GHCR 이미지](https://github.com/zongseung/Nemotron-agent/pkgs/container/nemotron-agent)를 받는다. 모델과 MLX는 내려받지 않는다. 공개 모델의 tokenizer.json만 내려받아 SHA-256을 확인하고 읽기 전용으로 연결한다. Docker 포트는 127.0.0.1에만 공개한다. 실제 주소를 저장하려면 저장소 루트에 Git이 무시하는 .env 파일을 만들고 EXO_ORIGIN 값을 기록한다. 터미널에 export한 값은 .env보다 우선한다.

| 명령 | 동작 |
|---|---|
| `./scripts/macbook.sh check` | 로컬 상태와 사설 EXO 모델 목록 확인 |
| `./scripts/macbook.sh stop` | 맥북 게이트웨이만 중지 |
| `./scripts/macbook.sh dev` | 터미널에 EXO_ORIGIN을 export한 뒤 로컬 Cargo로 실행. 먼저 같은 포트의 컨테이너를 중지한다. |
| `./scripts/macbook.sh build` | 맥북의 현재 코드로 개발용 Docker 이미지 빌드 및 실행 |
| `cargo test --locked --manifest-path backend/Cargo.toml` | 맥북 Rust 단위 테스트 |

OpenCode CLI를 사용하는 경우 작업할 프로젝트 폴더에서 `~/Developer/Nemotron-agent/scripts/opencode-gateway.sh`를 실행한다. 설치 위치가 다르면 경로를 조정한다. 이 명령은 해당 프로세스에만 설정 파일을 지정한다. 데스크톱 앱에서는 기존 EXO 공급자의 baseURL을 `http://127.0.0.1:8787/v1`로 설정한다. 기존에 52425로 직접 연결하던 클라이언트는 주소를 변경하기 전까지 게이트웨이를 거치지 않는다.

## 실행 경계

- [Rust 게이트웨이](backend/src/main.rs)는 GET /healthz, GET /v1/models, POST /v1/chat/completions만 제공한다. 서버 관리 API와 클라이언트 인증 헤더는 전달하지 않는다. 게이트웨이별로 한 번에 생성 한 건만 허용한다. 추가 요청에는 HTTP 429를 반환하고 대기열에 저장하지 않는다. 연결을 닫으면 진행 중인 스트림도 해제한다. 요청 본문은 최대 16 MiB다.
- [요청 처리](backend/src/policy.rs)는 고유한 도구 이름 정렬, 동일 요청의 긴 스킬 중복 축소, 2,048토큰 요약 상한, Rust BM25 검색과 도구 결과 제한을 담당한다. 셸 출력에는 [Codex의 Rust 함수](token-budget/vendor/codex/ORIGIN)를 재사용한다. [Claude Code의 캐시 문서](https://code.claude.com/docs/en/prompt-caching)는 설계 참고 자료다.
- [추론 노드](overlay/src/exo/worker/engines/mlx/cache.py)는 모델, 템플릿, KV 캐시와 SSM 상태, 토큰 단위 반복 감지와 취소를 담당한다. 캐시는 검증된 공통 토큰 안에서 지침 끝, 마지막 질문 전, 생성 직전 상태를 우선해 최대 세 지점을 저장한다. 짧은 요청 하나가 긴 캐시를 밀어내는 현상도 완화한다.
- 기본 추론 모드에서는 토큰 예산 모듈과 Node 검색기를 불러오지 않는다. 기존 어댑터가 필요한 경우에만 별도 트리에서 `scripts/prepare.py --legacy-tools`, `scripts/build.sh`를 사용하고 실행 환경에 NEMOTRON_LEGACY_TOOLS=1을 설정한다. 이전 PyO3와 Context Mode FTS5 경로는 호환용으로 유지한다.

## 배포

[워크플로](.github/workflows/gateway.yml)는 main에 백엔드 관련 변경이 올라오면 GitHub 호스팅 ARM64에서 테스트하고, 모의 EXO로 스트리밍과 취소를 확인한 후에만 커밋 SHA와 latest 태그를 푸시한다. 모든 커밋에 이미지가 만들어지지는 않는다. 특정 빌드로 고정하려면 NEMOTRON_IMAGE에 `ghcr.io/zongseung/nemotron-agent@sha256:다이제스트`를 지정한 뒤 start를 실행한다. 로컬 소스는 이미지에 마운트되지 않는다.

## 구성

| 경로 | 용도 |
|---|---|
| [overlay/src/exo](overlay/src/exo) | EXO의 수정 및 신규 Python 파일 13개 |
| [upstream.json](upstream.json) | 적용할 EXO 태그와 변경 대상 원본 파일의 SHA-256 |
| [token-budget](token-budget) | Rust 및 PyO3 기반의 토큰 제한과 검색 |
| [context-mode](context-mode) | Context Mode에서 분리한 검색 의존성과 로컬 어댑터 |
| [opencode](opencode) | OpenCode 1.x 및 2.x용 EXO 설정 예제 |
| [cluster.py](cluster.py) | Mac A가 B와 C 사이를 연결하는 3노드 실행기 |
| [tests](tests) | 오프라인 회귀 테스트와 선택적 로컬 서버 검증 |

## Mac mini 노드 준비

이 프로젝트는 기존 EXO/MLX 실행 환경에 적용하는 소스 패키지다. 모델 가중치, 파이썬 배포본, 컴파일된 바이너리, SSH 키, 실제 IP와 대화 데이터를 포함하지 않는다. 세 노드 모두 같은 소스와 모델을 준비한다.

테스트 환경은 macOS Apple Silicon, Python 3.13, MLX 0.31.2, mlx-lm 0.31.3, Transformers 5.3.0이다. EXO의 Python 의존성, 네이티브 exo_pyo3_bindings, 대시보드가 필요하다. 기본 추론 설치에 Cargo, Node, Docker는 필요하지 않다. 소스 기준은 [EXO v1.0.71](https://github.com/exo-explore/exo/tree/v1.0.71)이다.

1. 기존 실행 환경의 Python을 `native/py/bin/python3.13`에 두고 Python 의존성을 `native/lm`, `native/early`, `native/base`에서 읽을 수 있도록 한다. 기존 환경을 연결할 때는 개별 폴더를 연결하고 실행 중인 EXO 소스와 빌드 출력은 분리한다.
2. [Cascade 3 4bit](https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit) 가중치를 각 노드의 `~/.exo/models/mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`에 준비한다.
3. 각 노드의 저장소 루트에서 아래 명령을 실행한다. 준비 스크립트는 대상 원본을 검증하고 새 디렉터리만 생성한다.

```sh
git clone --depth 1 --branch v1.0.71 https://github.com/exo-explore/exo.git ../exo-1.0.71
python3 scripts/prepare.py ../exo-1.0.71
./scripts/test.sh
```

## 세 노드 연결

각 노드의 홈 디렉터리에 `Nemotron-agent`를 둔다. 세 노드에서 같은 고유 클러스터 식별자를 한 줄로 적은 `namespace` 파일을 준비한다. A에서 `ssh.conf.example`을 `ssh.conf`로 복사한 뒤 B와 C의 실제 주소와 사용자, A의 각 링크에 대응하는 BindAddress를 지정한다. SSH 호스트 키와 비대화형 접속은 미리 확인한다. 이 실행기는 전용 링크 두 개와 SSH 포트 포워딩을 전제로 한다.

```sh
python3 cluster.py --start
python3 cluster.py
./scripts/cache-check.command
```

실행기는 B → A → C 순으로 52개 레이어를 나눠 처리한다. 시작 시 여유 메모리에 따라 분배가 달라진다. `--preview`는 실행 중인 API에서 현재 여유 메모리로 새 배치안을 계산한다. 이미 로딩된 모델의 실제 분배는 `/state`에서 확인한다.

API는 52425번 포트에 바인딩된다. 신뢰하는 사설망으로 접근을 제한한다. 설정 예제의 local 값은 클라이언트 자리표시자이며 서버 접근을 보호하지 않는다. 공개 인터넷에 그대로 노출하지 않는다.

## OpenCode

설치된 버전에 맞게 [1.x 설정](opencode/exo-code.v1.json) 또는 [2.x 설정](opencode/exo-code.v2.json)의 EXO 공급자와 exo-code 에이전트를 기존 설정에 병합한다. 맥북에서 baseURL은 로컬 게이트웨이 주소로 유지한다. 도구 검색은 허용하고 셸은 승인 요청으로 설정한다. 컨텍스트는 1,048,576토큰, 일반 입력 상한은 131,072토큰이다. 최대 컨텍스트 값이 가득 찬 상태의 메모리 적합성을 보장하지 않는다.

## 실측 및 확인

[합성 입력 실측](docs/cache-results.json)은 16GB Mac mini 세 대에서 조건당 한 번씩 기록했다. 2,951토큰 중 질문의 숫자만 바꾼 경우 2,816토큰을 재사용했고 첫 응답은 6.854초에서 1.174초로 줄었다. 같은 입력을 반복하면 0.457초였다. 입력 앞부분을 바꾸거나 캐시가 비어 있으면 여전히 약 7초가 걸렸다. 실제 프로젝트의 도구 실행과 답변 생성은 별도다.

`python3 tests/probe_cache.py`는 로컬 서버에 합성 요청 7건을 보낸다. `python3 tests/verify_output.py`는 서로 다른 답을 요구하는 요청 3건으로 복원 결과를 확인한다. 두 테스트 모두 유휴 상태를 점검하지만 기존 캐시가 교체될 수 있다. 읽기 전용 확인에는 `scripts/cache-check.command`를 사용한다.

[출처 및 라이선스](THIRD_PARTY.md)
