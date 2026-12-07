"""columbus_ntl/columbus_model.py

`SenseiverColumbus` — the Senseiver used with the masked-Columbus loader.

Inherits the ``SenseiverKNN`` architecture (decoder swap by ``prior_mode``, and
``forward`` routing of prior/tokens), so ``prior_mode`` ∈ {none, feature, gate,
retrieval} all work. The only customisation is ``training_step``:

  * it unpacks the columbus batch ``(sensor_in, coords, field, p [, prior [, tokens]])``
    — ``p`` (the random sensor fraction) sits at index 3, unlike the base kNN batch;
  * it adds the retrieval aux loss and logs the **random sensor fraction** ``p`` (as
    ``sensor_pct``), the actual (uncapped) ``n_sensors``, and the gate ``alpha`` next to
    ``train_loss`` so the per-batch sensor percentage is visible live during training.

Adds no parameters, so a checkpoint is interchangeable with ``SenseiverKNN`` for eval.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "senseiver", _ROOT / "knn"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch.nn.functional as F                      # noqa: E402
from senseiver_knn import SenseiverKNN                # noqa: E402  knn/


class SenseiverColumbus(SenseiverKNN):
    def training_step(self, batch, batch_idx):
        sensor_in, coords, field_values, p = batch[0], batch[1], batch[2], batch[3]
        # batch tail is (... [, prior [, tokens]] [, cov]); cov (if any) is always LAST.
        rest = list(batch[4:])
        cov = rest.pop() if int(getattr(self.hparams, "n_cov", 0) or 0) > 0 else None
        prior = rest[0] if len(rest) > 0 else None
        tokens = rest[1] if len(rest) > 1 else None
        pred = self(sensor_in, coords, prior, tokens, cov)  # forward routes by prior_mode
        loss = F.mse_loss(pred, field_values, reduction="sum")

        dec = self.decoder_1
        if getattr(dec, "last_aux", None) is not None:            # retrieval deep supervision
            aux_w = float(getattr(self.hparams, "aux_weight", 0.1) or 0.0)
            if aux_w > 0:
                loss = loss + aux_w * F.mse_loss(dec.last_aux, field_values, reduction="sum")

        self.log("train_loss", loss / field_values.numel(), on_step=True,
                 on_epoch=True, prog_bar=True, batch_size=1)
        # live view of the random per-batch sensor split (p) and the uncapped count
        self.log("sensor_pct", 100.0 * float(p), on_step=True, on_epoch=False,
                 prog_bar=True, batch_size=1)
        self.log("n_sensors", float(sensor_in.shape[1]), on_step=True, on_epoch=False,
                 prog_bar=True, batch_size=1)
        if getattr(dec, "last_alpha", None) is not None:
            self.log("alpha", dec.last_alpha.mean(), on_step=False, on_epoch=True,
                     prog_bar=True, batch_size=1)
        return loss
