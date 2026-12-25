# Nemotron-agent

Mac mini 세 대에서 NVIDIA Nemotron Labs Cascade 3 30B A3B 4bit를 실행하고 OpenCode에 연결하는 EXO 확장 프로젝트다. EXO v1.0.71의 변경 파일과 Rust 도구 결과 처리기, 검색 모듈, OpenCode 설정 예제, 회귀 테스트를 포함한다.

## 무엇을 개선하나

- **입력 재사용** — 검증된 공통 토큰 안에서 복원할 수 있는 가장 긴 위치를 선택한다. 하이브리드 모델의 순차 상태는 항목당 최대 세 지점에 둔다. 고정 지침 끝, 마지막 질문 직전, 생성 직전을 우선한다.
- **메모리 관리** — 장치별 메모리 사용률 중 최댓값을 본다. 짧은 보조 요청 하나가 유일한 긴 캐시를 밀어낼 때 보조 요청의 캐시 저장을 한 번 생략할 수 있다. 높은 메모리 압박에서는 기존 제거 정책으로 돌아간다.
- **도구 결과** — Rust가 모델 토크나이저로 도구 결과를 제한한다. 큰 파일의 첫 페이지는 질문에 맞는 줄을 우선한다. Node의 인메모리 SQLite FTS5를 사용할 수 없으면 Rust 검색을 사용한다. 클라이언트 파일 경로를 서버에서 열지 않는다.
- **에이전트** — 함수 도구 순서를 고정한다. 같은 요청에 이미 있는 긴 스킬의 동일한 재호출은 첫 본문을 참조하고 새 인자를 유지한다. 연결이 끊긴 요청과 대기 작업 정리, 요약 출력 제한과 반복 생성 감지도 포함한다.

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

## 준비

이 프로젝트는 기존 EXO/MLX 실행 환경에 적용하는 소스 패키지다. 모델 가중치, 파이썬 배포본, 컴파일된 바이너리, SSH 키, 실제 IP와 대화 데이터를 포함하지 않는다. 세 노드 모두 같은 소스와 모델을 준비한다.

테스트 환경은 macOS Apple Silicon, Python 3.13, MLX 0.31.2, mlx-lm 0.31.3, Transformers 5.3.0이다. EXO의 Python 의존성, 네이티브 exo_pyo3_bindings, 대시보드, Rust/Cargo가 필요하다. FTS5 경로는 Node.js 24.15 이상에서 검증했다. 소스 기준은 [EXO v1.0.71](https://github.com/exo-explore/exo/tree/v1.0.71)이다.

1. 기존 실행 환경의 Python을 `native/py/bin/python3.13`에 두고 Python 의존성을 `native/lm`, `native/early`, `native/base`에서 읽을 수 있도록 한다. 기존 환경을 연결할 때는 개별 폴더를 연결하고 실행 중인 EXO 소스와 빌드 출력은 분리한다.
2. [Cascade 3 4bit](https://huggingface.co/mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit) 가중치를 각 노드의 `~/.exo/models/mlx-community--Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`에 준비한다.
3. 각 노드의 저장소 루트에서 아래 명령을 실행한다. 준비 스크립트는 대상 원본을 검증하고 새 디렉터리만 생성한다.

```sh
git clone --depth 1 --branch v1.0.71 https://github.com/exo-explore/exo.git ../exo-1.0.71
python3 scripts/prepare.py ../exo-1.0.71
./scripts/build.sh
(cd token-budget && cargo test --locked)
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

설치된 버전에 맞게 [1.x 설정](opencode/exo-code.v1.json) 또는 [2.x 설정](opencode/exo-code.v2.json)의 EXO 공급자와 exo-code 에이전트를 기존 설정에 병합한다. 다른 장치에서는 baseURL의 루프백 주소를 사설 서버 주소로 바꾼다. 도구 검색은 허용하고 셸은 승인 요청으로 설정한다. 컨텍스트는 1,048,576토큰, 일반 입력 상한은 131,072토큰이다. 최대 컨텍스트 값이 가득 찬 상태의 메모리 적합성을 보장하지 않는다.

## 실측 및 확인

[합성 입력 실측](docs/cache-results.json)은 16GB Mac mini 세 대에서 조건당 한 번씩 기록했다. 2,951토큰 중 질문의 숫자만 바꾼 경우 2,816토큰을 재사용했고 첫 응답은 6.854초에서 1.174초로 줄었다. 같은 입력을 반복하면 0.457초였다. 입력 앞부분을 바꾸거나 캐시가 비어 있으면 여전히 약 7초가 걸렸다. 실제 프로젝트의 도구 실행과 답변 생성은 별도다.

`python3 tests/probe_cache.py`는 로컬 서버에 합성 요청 7건을 보낸다. `python3 tests/verify_output.py`는 서로 다른 답을 요구하는 요청 3건으로 복원 결과를 확인한다. 두 테스트 모두 유휴 상태를 점검하지만 기존 캐시가 교체될 수 있다. 읽기 전용 확인에는 `scripts/cache-check.command`를 사용한다.

[출처 및 라이선스](THIRD_PARTY.md)
