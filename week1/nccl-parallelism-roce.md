# GPU Networking Study

AI 학습 클러스터의 GPU 인터커넥트 / 분산 학습 통신 스택 스터디 기록.

## 인덱스

| Week | 주제 | 노트 |
|---|---|---|
| Week 1 | 병렬화 전략(ZeRO/FSDP) · NCCL · RoCE(PFC/ECN) | [week1/nccl-parallelism-roce.md](week1/nccl-parallelism-roce.md) |

## 큰 그림

분산 학습의 통신 스택은 위에서 아래로 다음과 같이 엮인다.'@ | Out-File -FilePath ".\README.md" -Encoding utf8
@'
# Week 1 — 병렬화 전략 · NCCL · RoCE(PFC/ECN)

> 한 줄 요약: 병렬화 전략이 "어떤 통신이 얼마나 발생하는지"를 정하고 → NCCL이 그 통신(collective)을 실제로 실행하고 → RoCE(PFC/ECN)가 그 트래픽을 무손실로 실어 나른다.

## Part 1. 병렬화 전략과 NCCL

### 1-1. 왜 병렬화가 필요한가 — 메모리부터
Adam + mixed precision 기준 파라미터당: 파라미터 fp16 2B + 그래디언트 fp16 2B + 옵티마이저 상태 fp32 12B = 약 16B.
7B 모델이면 상태값만 ~112GB → 단일 GPU(80GB)에 안 들어감. 핵심: 가장 무거운 건 옵티마이저 상태(12B). ZeRO는 여기를 노린다.

### 1-2. 세 가지 병렬화 축
- Data Parallel(DP): 데이터 배치 분할, 그래디언트 All-Reduce
- Tensor Parallel(TP): 레이어 내부 행렬 분할, All-Reduce/All-Gather (매 레이어, 빈번)
- Pipeline Parallel(PP): 레이어를 단계로, 단계 간 activation P2P send/recv
전통 DP는 GPU마다 모델 전체 사본 → 메모리 낭비. ZeRO/FSDP는 이를 없앤 "진화한 DP".

### 1-3. ZeRO (DeepSpeed) 3단계
- ZeRO-1: 옵티마이저 상태만 분할 → 메모리 1/4, 통신량 DP와 동일
- ZeRO-2: + 그래디언트 분할 → 통신량 DP와 비슷
- ZeRO-3: + 파라미터 분할 → 메모리 GPU 수에 선형 절감. forward/backward마다 파라미터 All-Gather → 통신량 DP 대비 약 1.5배
본질: ZeRO-3로 갈수록 메모리 절약 but 통신 증가 → 네트워크가 좋아야 의미 있음.

### 1-4. FSDP — PyTorch 네이티브 ZeRO-3
1) 평소 각 GPU는 파라미터 자기 몫(shard)만 보관
2) Forward 레이어 차례 → All-Gather로 전체 모음
3) 계산 후 즉시 버림(reshard) → 메모리 회수
4) Backward도 All-Gather → 그래디언트 계산 → Reduce-Scatter로 각자 몫만 남김
"필요할 때만 모으고 쓰고 나면 버린다". 최신은 FSDP2(DTensor per-parameter sharding)로 이동 중 → 버전 확인 필요.

### 1-5. NCCL — collective 실행 엔진
- All-Reduce = Reduce-Scatter + All-Gather (가장 중요한 primitive)
- Ring: 대역폭 최적, 큰 메시지 유리
- Tree: 지연 최적, GPU 많고 작은 메시지 유리
- 토폴로지 인식: 노드 내 NVLink/NVSwitch, 노드 간 IB/RoCE 자동 구분
- NVLS/SHARP: NVSwitch가 직접 reduction(in-network) → All-Reduce 가속
디버깅: NCCL_DEBUG=INFO, NCCL_TOPO_DUMP_FILE. 느릴 때 90%는 NVLink 대신 PCIe/네트워크로 빠진 토폴로지 문제.

## Part 2. RoCE 운영 — PFC / ECN
이더넷은 lossy인데 RDMA는 한 패킷만 드롭돼도 성능 급락(go-back-N). 그래서 무손실을 PFC/ECN으로 만든다.

### 2-1. PFC (Priority Flow Control)
- IEEE 802.1Qbb. 8개 우선순위 클래스, RDMA 클래스만 별도 관리
- ingress 버퍼 임계치 도달 → 업스트림에 PAUSE 프레임 → 드롭 방지
- 함정: Head-of-line blocking / Congestion spreading / PFC deadlock(→ watchdog 필수) / PFC storm

### 2-2. ECN + DCQCN
- ECN: 큐 차오르면 드롭 대신 IP 헤더 마킹. Kmin/Kmax 임계치
- DCQCN: 수신측 ECN 수신 → 송신측에 CNP 회신 → 송신 rate 감소 → 점진 회복
원칙: ECN/DCQCN이 먼저 일하고 PFC는 거의 안 터지게. PFC 자주 발동 = 튜닝 잘못된 것.

### 2-3. 운영 체크포인트
- Lossless priority(전용 DSCP) / 버퍼 headroom / ECN Kmin·Kmax 균형 / PFC watchdog / End-to-end DSCP 일관성

### 2-4. IB냐 RoCE냐
- InfiniBand: credit-based로 태생적 무손실, 튜닝 부담 적음. 비싸고 벤더 종속
- RoCEv2: 이더넷 자산 활용 + L3 라우팅. PFC/ECN 튜닝 직접 감당
결론: RoCE가 싸 보여도 운영 비용(사람·시간)이 IB 비용을 상쇄할 수 있다.

## 다음 스터디 후보
1. DCQCN 파라미터 튜닝 — Microsoft, Congestion Control for Large-Scale RDMA
2. FSDP2 + ZeRO-3 통신량 실측
