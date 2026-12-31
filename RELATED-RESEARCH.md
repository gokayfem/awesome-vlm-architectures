# Spatial decisions, video memory and model adaptation

These readings follow the path from visual input to a decision. Each note identifies the part of the system to look for in the paper. The illustrated [architecture catalog](README.md) counts model entries separately. Co-author Yuhan Zhu [nominated these papers](https://github.com/gokayfem/awesome-vlm-architectures/issues/11).

## How can a model select a location or a time interval?

- [MJev-Spatial](https://arxiv.org/abs/2610.22276) scores candidate answers using the backbone's query and key projections. A point on an image and a numerical estimate can both be represented as choices.
- [VideoJev](https://arxiv.org/abs/2610.18615) uses one scoring head for time intervals and text choices. Multiple questions can share the computation for a video prefix.
- [TimeLens2](https://arxiv.org/abs/2607.17423) trains Qwen3-VL to return multiple intervals for a query. Its reward measures how far the predicted intervals lie from verified spans along the timeline.

## What should a video system encode, remember or revisit?

- [VideoChat3](https://arxiv.org/abs/2607.14935) extends an image transformer into the time dimension and varies frame resolution to control the cost of processing a stream.
- [OneStreamer](https://arxiv.org/abs/2610.01762) organizes timestamped captions into a hierarchy for later questions. Training selects examples of waiting and state changes so long silent stretches do not dominate response timing.
- [JoyAI-VL-Interaction](https://arxiv.org/abs/2606.14777) makes a decision each second to wait, speak or delegate work. A background model can handle a longer task while observation continues.
- [Video-o3](https://proceedings.mlr.press/v306/zeng26y.html) learns to inspect selected segments repeatedly and stop once it has enough evidence. An attention mask separates steps while retaining their shared context.

## How can pretrained representations serve a new task?

- [FreeRet](https://proceedings.mlr.press/v306/zhu26ba.html) extracts embeddings from intermediate layers for retrieval, then uses the same model to rerank candidates without further training.
- [Self-TPT](https://link.springer.com/article/10.1007/s11263-026-03019-3) uses a self-supervised objective to adapt text prompts for a known class set ahead of image inference.
- [AWT](https://arxiv.org/abs/2407.04603) weights augmented image views and class descriptions by prediction entropy, then aligns them using optimal transport.
