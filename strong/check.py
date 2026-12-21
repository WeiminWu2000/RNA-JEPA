"""Direct numerical checks against public GenBio code."""

from .raw.modeling_rnabert import RNABertModel, RNABertConfig
from .raw.tokenization_rnabert import RNABertTokenizer
from .raw.rna_ss_utils import prob_mat_to_sec_struct, ss_f1
from .encoder import encode, ref_head, reference_weights, tokenize
from .benchmark import rows_for, RAW, ROOT, relaxed, official
from rna_jepa.data import save
import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def check():
    cfg = RNABertConfig.from_json_file(str(RAW / "config.json"))
    tokenizer = RNABertTokenizer(str(RAW / "vocab.txt"), version="v2")
    enc, head, t = reference_weights()
    model = RNABertModel(cfg)
    model.load_state_dict(enc, strict=True)
    model.eval().cuda()
    rows = rows_for("validation")[100:102]
    ids = tokenize(rows)
    tokens = tokenizer([r["s"] for r in rows], return_tensors="pt", padding=True)
    assert torch.equal(ids.cpu(), tokens.input_ids)
    ref = model(ids, attention_mask=ids.ne(0).long()).last_hidden_state[:, 1:-1]
    w = {k: v.cuda() for k, v in enc.items()}
    fast, _ = encode(ids, w)
    delta = (ref - fast).abs().max().item()
    print("max error", delta, flush=True)
    torch.testing.assert_close(fast, ref, rtol=0.001, atol=0.001)
    s = rows[0]["s"]
    h = fast[0, : len(s)]
    a = h[:, None].expand(-1, len(s), -1)
    x = torch.stack([a, a.transpose(0, 1)], -1).flatten(2)
    i, j = torch.tril_indices(len(s), len(s), -1)
    x[i, j] = x[j, i]
    y = F.linear(x, head["in_to_conv.weight"], head["in_to_conv.bias"])
    left = F.linear(h, head["in_to_conv.weight"][:, 0::2], head["in_to_conv.bias"])
    right = F.linear(h, head["in_to_conv.weight"][:, 1::2])
    z = left[:, None] + right[None, :]
    z[i, j] = z[j, i]
    torch.testing.assert_close(y, z, atol=1e-4, rtol=1e-4)
    prob = ref_head(h, head).sigmoid().cpu().numpy()
    pred = official(prob, s, t)
    matrix = prob_mat_to_sec_struct(prob.copy(), s, t)
    truth = np.zeros_like(matrix)
    for i, j in rows[0]["p"]:
        truth[i, j] = truth[j, i] = 1
    assert set(map(tuple, pred)) == set(zip(*np.where(np.triu(matrix, 1))))
    score = relaxed(pred, rows[0]["p"])
    assert abs(score - ss_f1(truth, matrix)) < 1e-8
    save(
        ROOT / "check.json",
        dict(
            encoder_max_error=delta,
            projection_max_error=(y - z).abs().max().item(),
            threshold=t,
            ids=[r["id"] for r in rows],
            score=score,
        ),
    )


if __name__ == "__main__":
    check()
