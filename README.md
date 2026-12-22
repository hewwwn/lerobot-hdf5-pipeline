# lerobot-hdf5-pipeline

공개 로봇 데이터셋(LeRobot v3.0)을 에피소드별 HDF5로 바꾸는 파이프라인입니다. 변환할 때마다 검증을 돌리고, 원본 파일의 출처와 버전을 RDB 메타데이터로 남깁니다. 실패한 작업은 다시 돌리고(Retry), 변환 기준이 바뀌면 지난 데이터를 새 버전으로 다시 만듭니다(Backfill).

이 프로젝트에서 묻고 확인한 질문은 아래 다섯 가지입니다.

| 질문 | 확인한 방법 | 결과 |
|---|---|---|
| 카메라 2대와 관절 데이터의 시각이 맞는가? | 영상 프레임 시각과 상태 기록 시각을 에피소드마다 비교 | 실제 50개 에피소드 최대 차이 0.002ms (허용 16.7ms) |
| 잘못된 데이터가 학습용 버전에 들어가지 않는가? | 정상 에피소드에 결함 7종을 하나씩 넣고 검증 | 7종 모두 해당 검사에서 검출 (1종은 경고로 기록) |
| 중간에 실패해도 기존 데이터가 남는가? | NAS 쓰기 오류 주입, 파일 1바이트 변조, 새 버전 생성 | 재시도로 복구, 변조 파일 재생성, 기존 버전 파일 해시 그대로 |
| 이미지를 HDF5에 어떤 방식으로 저장할까? | 같은 에피소드로 저장 방식 8종 비교 | JPEG q90 채택: 원본 대비 10.8배 작고 무작위 프레임 읽기 약 3ms |
| 작업자 여러 개가 동시에 돌아도 맞는가? | 실제 50개 에피소드를 변환 프로세스 3개가 PostgreSQL 카탈로그로 동시에 처리 | 50개가 정확히 한 번씩 변환(17·17·16), 시도 1회, 버전 complete |

## 데이터

- `lerobot/koch_pick_place_5_lego` (Apache-2.0), 리비전 `af1f4ff76be9fa752424b176125119744a6ef3f6`로 고정
- Koch 로봇 팔 6자유도, 카메라 2대(laptop, phone, 640×480, AV1), 30fps
- 전체 **50개 에피소드, 37,972프레임**(원본 파일 19개, 약 2GB)을 처리했습니다(`docs/full_run_50.json`). 처음에는 영상 파일 2개분(19개 에피소드, 13,391프레임)으로 만들었고, 아래 "실패와 복구"의 실험 일부는 그때 한 것입니다.
- 실제 데이터에서 찾은 결함: phone 카메라가 에피소드 37의 382번 프레임부터 38의 237번 프레임까지 같은 화면을 반복합니다(732프레임, 약 24초). 원본 AV1 영상을 직접 디코딩해 확인했으므로 변환 문제가 아닙니다. `frozen_camera`는 경고라 두 에피소드는 버전에 남고, 검사 결과에 기록됩니다.
- NAS는 로컬 디렉터리(`$NAS_ROOT`)로 대신했습니다. 경로 구조와 원자적 쓰기(임시 파일 → fsync → rename)는 NAS 마운트에서도 같은 방식으로 동작하도록 짰지만, 실제 NAS에서 돌려 보지는 않았습니다.

```
$NAS_ROOT/
  raw/<dataset>/            원본 (SOURCE.json에 repo·리비전·라이선스)
  processed/<dataset>/v1/   episode_000000.h5 … MANIFEST.json
  processed/<dataset>/v2/
  meta/catalog.sqlite       메타데이터 DB
  meta/metrics/<명령>.prom  Prometheus textfile 지표
```

## 사용법

```bash
pip install -r requirements.txt
export NAS_ROOT=/path/to/nas
python scripts/fetch_lerobot.py lerobot/koch_pick_place_5_lego --revision af1f4ff7... --files 0,1
python -m pipeline.cli ingest   koch_pick_place_5_lego              # 원본 해시 기록, 에피소드 등록
python -m pipeline.cli convert  koch_pick_place_5_lego --version v1 # 변환 + 검증 (다시 돌리면 바뀐 것만)
                                     # --max-invalid-fraction 0.05: 격리를 허용할 에피소드 비율(버전마다 고정)
python -m pipeline.cli retry    koch_pick_place_5_lego --version v1 # failed·corrupt만 다시
python -m pipeline.cli verify   koch_pick_place_5_lego --version v1 # 저장된 파일 해시 재확인
python -m pipeline.cli backfill koch_pick_place_5_lego --version v2 --resize 224
python -m pipeline.cli report   koch_pick_place_5_lego
python -m pipeline.cli serve    --port 8000                         # 읽기 전용 데이터셋 조회 API
python -m pytest -q                                                 # SQLite로 34개
PG_TEST_URL=postgresql://user@host/postgres python -m pytest -q     # PostgreSQL에서도 같은 테스트를 돌려 58개

# 메타데이터 DB를 PostgreSQL에 둘 때 (기본은 $NAS_ROOT/meta/catalog.sqlite)
export CATALOG_URL=postgresql://user@host/catalog

# Docker: 저장소 루트를 /nas로 붙임
docker build -t lhp .
docker run --rm -v $NAS_ROOT:/nas lhp convert koch_pick_place_5_lego --version v1
docker run -d -v $NAS_ROOT:/nas -p 8000:8000 lhp serve
```

## 데이터셋 조회 API (`pipeline/api.py`)

학습하는 사람이 "어떤 버전이 있고, 그 버전에 어떤 파일이 들어 있고, 각 파일이 어느 원본에서 왔는지"를 DB에 직접 붙지 않고 확인하는 읽기 전용 API입니다(FastAPI). CLI와 같은 메타데이터 DB를 읽고 쓰지는 않으며, 요청마다 연결을 따로 열어 변환 작업과 함께 돌릴 수 있습니다.

| 경로 | 돌려주는 것 |
|---|---|
| `GET /health` | DB 연결 확인, 엔진(sqlite · postgresql) |
| `GET /datasets` | 데이터셋, 원본 저장소·리비전·라이선스, 에피소드 수 |
| `GET /datasets/{name}/versions` | 버전별 상태(building · held · complete), 격리 허용 비율, 상태별 에피소드 수, MANIFEST 해시 |
| `GET /datasets/{name}/versions/{version}` | 위 내용 + 변환 설정, 실패한 검사별 수, 격리된 에피소드 |
| `GET /datasets/{name}/versions/{version}/episodes` | 에피소드 파일 목록. `status`(ok 등)·`task`(부분 일치)로 거르고 `limit`·`offset`으로 나눔 |
| `GET /datasets/{name}/versions/{version}/episodes/{index}` | 파일 경로·해시·시도 횟수, 검사 결과 전체, 원본 추적(원본 저장소 리비전 → 이 에피소드를 잘라 온 parquet·영상 파일과 그 sha256) |

없는 이름은 404, 허용되지 않는 `status`는 422입니다.

## 에피소드 HDF5 구조

```
/timestamp                           (T,)          float64  에피소드 시작부터 초
/frame_index                         (T,)          int64
/observation/state                   (T, 6)        float32
/action                              (T, 6)        float32
/observation/images/laptop|phone     (T,)          JPEG 바이트 (프레임마다 하나)
/observation/images/<cam>_timestamp  (T,)          float64  영상에서 읽은 프레임 시각
/observation/images_224/<cam>        (T,)          v2에서 추가한 224×224 사본
attrs: provenance (원본 repo·리비전, 원본 파일별 sha256, 에피소드가 들어 있는 행 범위·영상 구간,
       변환기 버전, 코드 커밋, 변환 시각), params (저장 방식)
```

LeRobot v3.0은 여러 에피소드를 한 parquet과 카메라별 mp4 하나에 이어 붙입니다. 그래서 에피소드는 parquet의 행 범위와 영상의 시간 구간으로 찾습니다. 영상 프레임 시각은 그 구간의 시작을 0으로 다시 맞춰 상태 기록 시각과 비교합니다. 에피소드 10은 laptop 영상이 file-001, phone 영상이 file-000에 있어 서로 다른 파일에서 읽었고, 동기화 검사를 통과했습니다.

## 메타데이터 DB

`pipeline/schema.sql` · 같은 스키마와 쿼리를 SQLite(기본)와 PostgreSQL 16에서 돌립니다. 처음에는 "두 DB 공통 문법"이라고 적었지만 실제로는 SQLite 전용 구문(`INSERT OR IGNORE`, `?` 자리표시자, `lastrowid`, `id INTEGER PRIMARY KEY` 자동 증가)이 섞여 있어 PostgreSQL에서 돌지 않았습니다. 지금은 이렇게 맞췄습니다.

- 삽입은 `RETURNING id`, 중복 무시는 `ON CONFLICT DO NOTHING`으로 바꿨습니다(두 DB 모두 지원).
- `pipeline/catalog.py`가 PostgreSQL에 연결할 때 `?`를 `%s`로 바꾸고, `id INTEGER PRIMARY KEY`를 identity 열로 바꿔 스키마를 만듭니다.
- 작업 점유는 SQLite에서는 `BEGIN IMMEDIATE`, PostgreSQL에서는 `SELECT … FOR UPDATE`로 행을 잠근 뒤 `running`으로 바꿉니다.
- 파일 크기 열은 2GB를 넘을 수 있어 `BIGINT`입니다.
- 테스트는 같은 코드를 두 DB에서 모두 돌리고(CI에 PostgreSQL 서비스 컨테이너), 실제 데이터 50개 에피소드도 PostgreSQL 카탈로그로 변환·검증했습니다.

### 여러 작업자 동시 실행

같은 버전을 프로세스 여러 개가 함께 변환하는 테스트(`tests/test_concurrency.py`, 작업자 4개)를 처음 돌렸을 때 네 가지 문제가 실제로 나왔습니다.

| 문제 | 원인 | 고친 방법 |
|---|---|---|
| 작업자 3개가 시작하자마자 죽음 | 같은 버전을 동시에 만들다 UNIQUE 제약 위반 | `ON CONFLICT DO NOTHING`으로 넣고, 모두 이긴 한 행을 다시 읽어 설정을 대조 |
| 에피소드 3개를 4번 변환 | 작업자가 읽은 뒤 다른 작업자가 끝낸 행을 다시 점유 | 점유할 때 상태·시도 횟수·갱신 시각이 읽은 값과 다르면 점유하지 않음 |
| 중복 에피소드 중 어느 쪽이 격리될지 실행마다 다름 | 두 사본이 동시에 끝나면 서로를 못 보거나 먼저 끝난 쪽이 남음 | 버전 행을 잠근 채 중복을 판정하고, 항상 번호가 작은 에피소드를 남김(이미 통과한 뒤쪽 사본은 invalid로 바꿈) |
| (코드 검토로 찾음) 먼저 끝난 작업자가 `complete`를 `building`으로 되돌릴 수 있음 | 버전 확정 판단이 서로 다른 시점의 상태를 봄 | 버전 확정을 버전 행 잠금 안에서 하나씩 처리, MANIFEST 임시 파일 이름을 프로세스마다 다르게 |

고친 뒤 이 테스트를 SQLite와 PostgreSQL에서 반복해 돌렸고, 실제 데이터 50개를 프로세스 3개로 변환해 각 에피소드가 정확히 한 번 변환된 것을 실행 기록(`run_event`)으로 확인했습니다. 1시간이 지난 `running` 점유는 죽은 작업자로 보고 넘겨받습니다(테스트 포함).

| 테이블 | 하는 일 |
|---|---|
| `dataset` | 원본 repo와 리비전. 같은 이름으로 다른 리비전을 등록하면 거부 |
| `raw_file` | NAS의 원본 파일마다 sha256·크기. 등록 뒤 내용이 바뀌면 `ingest`가 멈춤 |
| `episode` | 에피소드가 어느 원본 파일의 어느 구간에 있는지 |
| `dataset_version` | 변환 설정 한 묶음(v1, v2)과 격리 허용 비율. 상태 building / held / complete. 같은 이름으로 설정을 바꾸면 거부 |
| `episode_file` | (에피소드, 버전)마다 HDF5 한 개. 상태 pending → running → ok / invalid / failed / corrupt, 시도 횟수, 마지막 오류, 입력 해시, 내용 해시 |
| `validation_result` | 파일마다 검사 결과와 상세 |
| `pipeline_run`, `run_event` | 명령 실행 기록과 에피소드별 단계·소요 시간 |

학습 결과에서 원본까지 거슬러 가는 경로: `dataset_version` → `episode_file` → `episode.source_json` → `raw_file.sha256` → `dataset.source_revision`.

## 검증

| 검사 | 등급 | 내용 |
|---|---|---|
| readable | 오류 | 파일이 열리고 필수 데이터가 있는지 |
| length_consistency | 오류 | 상태·행동·카메라별 프레임 수가 같은지 |
| timestamp_monotonic | 오류 | 시각이 계속 증가하는지 |
| frame_drop | 오류 | 프레임 간격이 1.5프레임보다 벌어진 곳과 빠진 프레임 수 |
| camera_sync | 오류 | 카메라 프레임 시각과 상태 시각 차이가 반 프레임(30fps에서 16.7ms) 이내인지 |
| finite_values | 오류 | 상태·행동에 NaN·Inf가 있는지 |
| frozen_camera | 경고 | 같은 이미지가 15프레임(0.5초) 넘게 이어지는지 |
| duplicate_episode | 오류 | 같은 버전 안에 상태·행동이 똑같은 에피소드가 있는지 |

오류 검사를 하나라도 통과하지 못한 에피소드는 `invalid`가 되고 격리됩니다. 처음에는 버전이 "전부 `ok`일 때만 `complete`"였습니다. 그러면 불량 에피소드 하나가 버전 전체의 배포를 끝없이 막아서, 지금은 이렇게 나눕니다.

| 버전 상태 | 조건 | MANIFEST |
|---|---|---|
| `building` | 아직 끝나지 않은 에피소드가 있음 (pending · running · failed · corrupt) | 없음 |
| `held` | 모두 끝났지만 `invalid`가 허용 수를 넘음 | 없음. 원인을 보고 원본을 고치거나 허용 비율이 다른 새 버전을 만듦 |
| `complete` | 모두 끝났고 `invalid`가 허용 수 이하 | `ok` 에피소드만 담고, 격리한 에피소드는 `quarantined`에 실패한 검사와 함께 적음 |

- 허용 수는 `floor(등록 에피소드 수 × max_invalid_fraction)`이고, 기본값은 0.05입니다. 50개 에피소드면 2개, 19개면 0개입니다.
- 허용 비율은 버전을 만들 때 정해지며, 같은 버전 이름으로 바꾸면 거부합니다. 어느 버전이 무엇을 뺐는지가 버전 이름만으로 정해지게 하려는 것입니다.
- `failed`(변환 자체가 실패)는 격리 대상이 아닙니다. 재시도로 해결할 문제라 버전을 `building`에 둡니다.

### 결함 주입 결과 (`scripts/inject_faults.py`, 실제 에피소드 0 사용)

| 넣은 결함 | 잡아낸 검사 | 버전 제외 |
|---|---|---|
| 프레임 5개 누락 | frame_drop (빠진 프레임 5) | 예 |
| 카메라 한 대 시각 50ms 어긋남 | camera_sync (phone 최대 50.0ms, 753프레임 전부 초과) | 예 |
| action에 NaN 1개 | finite_values | 예 |
| 카메라 2초 멈춤 | frozen_camera (60프레임 연속 같은 이미지) | 아니오 (경고) |
| 카메라 한 대 마지막 10프레임 없음 | length_consistency, camera_sync | 예 |
| 타임스탬프 순서 뒤바뀜 | timestamp_monotonic, frame_drop, camera_sync | 예 |
| 복사 중단으로 파일 절반만 기록 | readable | 예 |

7종 모두 의도한 검사에서 잡혔습니다. 두 경우는 다른 검사도 함께 실패했는데, 같은 원인이 여러 증상으로 나타난 것입니다. 상세는 `docs/fault_injection.json`.

## 실패와 복구

실제 데이터로 확인한 것:

- **일시 오류 재시도:** `FAULT_TRANSIENT=3,7:1`로 에피소드 3과 7의 첫 쓰기를 실패시켰습니다. 두 에피소드 모두 두 번째 시도에서 변환됐고 시도 횟수가 DB에 남았습니다. 데이터 오류(예: 행 범위가 다른 에피소드를 가리킴)는 재시도하지 않고 바로 `failed`로 둡니다. 원본 파일이 없을 때(`FileNotFoundError` 등)도 같습니다. 처음에는 모든 `OSError`를 일시 오류로 보고 세 번 재시도했는데, 기다려도 파일이 생기지 않으므로 바로 `failed`로 두고, 파일이나 마운트가 돌아온 뒤 `retry`로 다시 돌리게 바꿨습니다.
- **저장 뒤 손상:** 변환된 에피소드 5의 파일 중간 1바이트를 바꿨습니다. `verify`가 해시 불일치로 `corrupt` 처리하고 버전을 `building`으로 되돌렸고, `retry`가 원본에서 다시 만든 뒤 `verify`를 통과했습니다.
- **증분 처리:** 영상 파일 1개분을 더 받은 뒤 `ingest` → `convert`를 다시 돌리자 새 에피소드 9개만 변환하고 기존 10개는 건너뛰었습니다.
- **Backfill:** v2(224×224 사본 추가)를 만드는 동안 v1의 HDF5와 MANIFEST의 sha256이 전후로 같았습니다. 각 버전은 별도 디렉터리에 쌓이고, 쓰기는 임시 파일에 한 뒤 이름을 바꿉니다.

테스트(`tests/`, SQLite 34개 · PostgreSQL 포함 58개)는 작은 가짜 LeRobot 데이터셋을 만들어 같은 경우를 확인합니다. 포함된 경우는 다음과 같습니다: 재시도 한도 초과 → `retry`로 복구, 버전 설정 변경 거부, 원본 파일 변경 거부, 불량 에피소드 격리(허용 안 → `held`, 허용 → `complete`와 `quarantined` 기록), 두 번째 작업자의 점유 거부, 여러 프로세스 동시 변환, 오래된 점유 회수, 원본 파일이 없을 때 재시도 없이 실패, 조회 API의 응답과 원본 추적.

CI(`.github/workflows/test.yml`)는 두 가지를 돌립니다. `pytest`는 위 테스트를 SQLite와 PostgreSQL 16 서비스 컨테이너에서 돌립니다. `docker`는 이미지를 빌드하고 `scripts/docker_smoke.sh`로 이미지 안에서 ingest → convert → verify → report를 돌린 뒤, 같은 이미지로 API를 띄워 버전 상태·격리·원본 추적을 확인합니다(메타데이터 DB는 PostgreSQL).

## 저장 방식 비교 (`scripts/bench_storage.py`, `docs/bench_storage.json`)

에피소드 0의 laptop 카메라 753프레임(원본 디코딩 694MB). 한 번 실행한 값이고, 이 컨테이너의 로컬 디스크에서 쟀습니다.

| 저장 방식 | 크기 | 압축비 | 쓰기 | 무작위 1프레임 | 순차 읽기 | PSNR |
|---|---|---|---|---|---|---|
| raw · 무압축 · 청크 1프레임 | 694.0MB | 1.0 | 0.4s | 1.05ms | 1,425fps | 무손실 |
| raw · lzf · 청크 1프레임 | 393.3MB | 1.76 | 5.1s | 4.88ms | 238fps | 무손실 |
| raw · gzip-4 · 청크 1프레임 | 281.9MB | 2.46 | 15.5s | 5.21ms | 195fps | 무손실 |
| raw · gzip-4 · 청크 32프레임 | 282.2MB | 2.46 | 15.4s | 148.2ms | 6.7fps | 무손실 |
| raw · gzip-4 · 청크 32프레임 · 읽기 캐시 64MB | 282.2MB | 2.46 | 15.4s | 154.6ms | 195.8fps | 무손실 |
| jpeg · q95 | 90.0MB | 7.71 | 1.9s | 3.14ms | 314fps | 42.7dB |
| **jpeg · q90 (채택)** | **64.5MB** | **10.76** | 1.8s | **2.97ms** | 364fps | 39.2dB |
| jpeg · q75 | 39.6MB | 17.52 | 1.4s | 2.36ms | 440fps | 34.8dB |

- 학습용 데이터 로더는 프레임을 무작위로 꺼내므로 무작위 1프레임 읽기 시간을 가장 중요하게 봤습니다. 청크를 32프레임으로 묶으면 한 프레임을 읽을 때도 32프레임(약 29MB)을 풀어야 해서 148ms가 걸렸습니다.
- 청크 32프레임에서 순차 읽기가 6.7fps로 느렸던 원인은 HDF5 기본 청크 캐시(1MB)가 청크 하나보다 작았기 때문입니다. 캐시를 64MB로 늘리자 195.8fps로 올라갔습니다. 이 과정에서 처음 작성한 읽기 함수가 프레임마다 데이터셋을 다시 열어 캐시를 버리고 있던 것도 찾아 고쳤습니다.
- PSNR은 원본 AV1 영상을 디코딩한 프레임과 비교한 값입니다. 원본 자체가 이미 손실 압축이므로, 센서 원본 대비 화질은 아닙니다.
- 무압축의 1.05ms는 방금 쓴 파일이 운영체제 캐시에 남아 있었을 가능성이 있습니다(캐시 비우기를 요청했지만 보장되지 않음).

## 관측

- 모든 단계가 한 줄 JSON 로그를 남깁니다(에피소드, 시도, 소요 ms, 실패한 검사).
- 명령마다 `meta/metrics/<명령>.prom`에 Prometheus textfile 형식으로 변환·실패·재시도 수, 검사별 실패 수, 쓴 바이트, 단계별 소요 시간 p50·p95를 씁니다.

## 한계

- 동시 실행은 한 컴퓨터에서 프로세스 3~4개로만 돌렸습니다. 여러 컴퓨터가 같은 NAS를 마운트해 쓰는 상황, 작업자 수십 개의 부하는 시험하지 않았습니다.
- 작업 점유 회수는 1시간 고정입니다. 변환이 1시간을 넘는 에피소드가 있으면 두 작업자가 같은 에피소드를 맡을 수 있습니다(heartbeat 없음).
- 전체 50개 실행의 소요 시간(프로세스 3개, 190초)은 한 번 잰 값이고, 작업자 수에 따른 비교는 하지 않았습니다.
- Docker 이미지는 CI와 로컬에서 가짜 데이터셋(에피소드 3개)으로만 돌렸습니다. 실제 데이터를 이미지로 변환하거나, 컨테이너를 여러 개 띄워 나눠 처리해 보지는 않았습니다.
- 조회 API에는 인증이 없습니다. 사내망 안에서 읽기 전용으로 쓰는 것을 전제로 했습니다.
- 시간 동기화 검사는 기록된 시각을 비교합니다. LeRobot 데이터는 이미 프레임과 상태 행이 짝지어져 있습니다. 센서마다 따로 기록된 원시 스트림을 맞추는 리샘플링은 하지 않았습니다.
- ROS 2 bag(MCAP)은 다루지 않았습니다.
