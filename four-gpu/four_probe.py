"""Benchmark-only per-worker probe. Each DP/TP rank writes its own observations."""
import hashlib
import json
import os
from pathlib import Path

import torch
from vllm.distributed import get_tensor_model_parallel_rank


class FourGPUProbe:
    def four_begin(self, digest=False):
        self._four_model = self.model_runner.get_model()
        self._four_saved = self._four_model.embed_multimodal
        self._four_rows = []
        self._four_digest = digest

        def encode(**kw):
            outputs = self._four_saved(**kw)
            items = []
            for embedding in outputs:
                checksum = None
                if self._four_digest:
                    checksum = hashlib.sha256(embedding.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()
                items.append(checksum)
            self._four_rows.append(items)
            return outputs

        self._four_model.embed_multimodal = encode
        return True

    def four_snapshot(self, label):
        dp = self.parallel_config.data_parallel_index
        tp = get_tensor_model_parallel_rank()
        model = self.model_runner.get_model()
        classifier = getattr(self, "list_language_only_loras", None)
        row = dict(dp=dp, tp=tp, pid=os.getpid(), cuda=torch.cuda.current_device(),
                   model=type(model).__name__, calls=self._four_rows,
                   certified=classifier() if classifier else None)
        path = Path(os.environ["FOUR_RANK_DIR"]) / f"{label}.dp{dp}.tp{tp}.json"
        path.write_text(json.dumps(row))
        self._four_rows = []
        return True

    def four_end(self):
        self._four_model.embed_multimodal = self._four_saved
        del self._four_saved, self._four_rows, self._four_model
        return True
