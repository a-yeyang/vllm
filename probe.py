"""A loopback-only benchmark worker extension. Enabled only for diagnostics."""
import hashlib

import torch


class EncoderProbe:
    def probe_start(self, digest=False):
        model = self.model_runner.get_model()
        self.probe_history = []
        self.probe_original = model.embed_multimodal

        def observe(**kwargs):
            outputs = self.probe_original(**kwargs)
            records = []
            for out in outputs:
                rec = {"shape": list(out.shape)}
                if digest:
                    raw = out.detach().contiguous().view(torch.uint8).cpu().numpy()
                    rec["sha256"] = hashlib.sha256(raw).hexdigest()
                records.append(rec)
            self.probe_history.append(records)
            return outputs

        model.embed_multimodal = observe
        return True

    def probe_read(self):
        rows, self.probe_history = self.probe_history, []
        return rows

    def probe_stop(self):
        self.model_runner.get_model().embed_multimodal = self.probe_original
        del self.probe_original
        return self.probe_read()
