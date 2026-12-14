# Architecture and experiment protocol

## Computation

1. A model backbone represents the input context as hidden state **h**.
2. A shared action-only controller observes **h**, the selected set, and the remaining budget. It can keep the set, replace one expert, add one, or stop. Its output is an action and, where applicable, an expert ID. It has no vocabulary projection. Expert identities are not assigned fixed production roles.
3. Each expert is a parameterized transformation of **h**. The runtime decides residency and transfers under a byte budget; the controller governs which computations are requested. Count all expert executions and transfers, even those for an expert later replaced. Budget exhaustion yields a bounded fallback, never hidden extra work.
4. A separate generation path combines the chosen expert outputs with the backbone representation and projects the result to vocabulary logits. The generation path, not the controller, is responsible for token prediction. The toy projection here is deliberately small.

## Testable hypotheses

- **Expert formation.** Prepare one approximately 50M expert in a verified host slot. Clone identical weights; send the copies different contextual training signals. Compare against independently prepared experts with a matched data and inference budget. Initial copies are interchangeable. Specialization requires that identity swaps on the same inputs and budgets change held-out predictions. Count source training once per clone group, then count alignment and controller training. Record held-out NLL, task scores, budget compliance, and run-to-run uncertainty.
- **Routing value.** Hold experts, generation weights, inputs, and cache policy fixed when comparing fixed and adaptive routing. Report activated expert calls, evictions, transfer bytes, held-out quality, median and tail latency. A replayed trace isolates the runtime; swapping expert identities isolates the learned differences. Any candidate evaluations used to train or run the controller must be counted.
- **Selective updates.** Compare a stable snapshot with an update to one relevant expert. Measure target gains and retained unrelated capabilities, then compare against broader updates at a matched budget.
- **Hardware separation.** TPU work tests training parity, recoverability, and distributed dispatch. CPU/RAM and SSD/RAM/VRAM benchmarks separately test real transfer latency, cache behavior, utilization, and quality. Toy counters do not substitute for either.

## Scale and status

The proposed total model targets are 1B, 7B, and conditionally 30B. Initial request: up to 64 concurrent v6e chips as an overall ceiling, with 16 sufficient for the core 30-day study (224 planned chip-hours). A separate conditional 30B phase targets 32 chips and up to 768 chip-hours; 64 only if profiling justifies it within that budget. No quota is claimed, and these are not chip-throughput measurements. No transformer training loop, accelerator backend, real SSD/VRAM paging, or official revised checkpoint is included here.

## 한국어 설명

공유 제어기는 답변을 만드는 언어 헤드가 아닙니다. 문맥과 남은 연산 한도를 보고 전문가의 유지·교체·추가·종료만 정합니다. 전문가가 만든 표현을 합쳐 다음 토큰을 예측하는 건 별도의 생성 경로입니다. SSD·RAM·VRAM 등에서 가중치를 언제 어디로 옮길지는 실행 계층의 역할입니다. 나중에 교체된 전문가의 연산과 전송도 비용에 포함합니다.

처음에는 약 50M 전문가 하나를 복제하므로 각 복제본의 함수는 같습니다. 서로 다른 문맥의 학습 신호를 받은 뒤, 같은 입력에서 전문가를 바꿨을 때 예측이 실제로 달라지는지 확인해야 분화 근거가 됩니다. 실험에선 독립 학습과 비교하면서 원본 학습과 복제 후 정렬 비용을 모두 셉니다. 동적 제어의 효과는 가중치·캐시·평가 입력을 동일하게 고정한 상태에서 검증합니다. 이 저장소의 코드는 그 경계를 확인하는 합성 예제이며, 실제 학습 결과나 장치 성능을 주장하지 않습니다.

## References

- [Sparse Upcycling](https://arxiv.org/abs/2212.05055)
- [SwapMoE](https://aclanthology.org/2024.acl-long.363/)
- [CECAR](https://arxiv.org/abs/2611.20119)
- [Google Cloud TPU v6e](https://docs.cloud.google.com/tpu/docs/v6e)
