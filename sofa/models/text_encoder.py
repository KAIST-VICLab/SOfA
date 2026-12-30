import torch


class JointTextEncoder:
    """Text encoder E_text: T5 features of the prompts d_j, averaged over the text tokens (Eq. 7).

    The prompts end with a period, as in the pre-training of the released encoder.
    """

    def __init__(self, name="google/t5-v1_1-base"):
        from transformers import AutoTokenizer, T5EncoderModel

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = T5EncoderModel.from_pretrained(name).eval()

    @torch.no_grad()
    def __call__(self, joint_names):
        """Returns one feature per joint name (J, 768)."""
        prompts = [f"A human skeleton joint of the {name}." for name in joint_names]
        tokens = self.tokenizer(prompts, return_tensors="pt", padding=True)
        features = self.model(**tokens).last_hidden_state
        is_text = tokens["attention_mask"].unsqueeze(-1)
        return (features * is_text).sum(1) / is_text.sum(1)
