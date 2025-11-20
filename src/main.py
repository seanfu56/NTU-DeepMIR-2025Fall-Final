"""
單檔 MusicGen inference 腳本

功能：
- 讀取官方預訓練的 MusicGen 模型（例如 facebook/musicgen-medium）
- 選擇性地載入你自己訓練的 LM 權重（用 MusicGenSolver 訓練出來的 checkpoint）
- 方便修改：duration / temperature / top_k / top_p / CFG 等生成參數
- 輸出 wav 檔

使用方式：
    python musicgen_infer.py

或在別的程式裡：
    from musicgen_infer import MusicGenRunner, GenerationConfig
"""

import argparse
from dataclasses import dataclass
from typing import List, Optional

import torch
from models.beam_search import BeamSearch
from audiocraft.data.audio import audio_write


# ===== 這裡集中管理你所有的 inference 參數 =====
@dataclass
class GenerationConfig:
    # 生成長度（秒）
    duration: float = 8.0

    # sampling 設定
    use_sampling: bool = True       # True = 用 sampling；False = greedy
    temperature: float = 1.0
    top_k: int = 250                # 0 或 None 表示關閉 top-k
    top_p: float = 0.0              # 0 或 None 表示關閉 top-p

    # classifier-free guidance 強度
    cfg_scale: float = 3.0          # cfg_coef in audiocraft (越大越靠 prompt)

    # 其他可能想玩的參數可以慢慢加進來
    two_step_cfg: bool = False      # 有些人會用 two-step cfg，有需要再開


class MusicGenRunner:
    """
    封裝 MusicGen + 自訂 LM 權重 + 生成設定
    """
    def __init__(
        self,
        base_model_name: str = "facebook/musicgen-medium",
        device: str = "cuda",
        dtype: str = "float16",
        lm_ckpt_path: Optional[str] = None,
        gen_cfg: Optional[GenerationConfig] = None,
    ):
        """
        Args:
            base_model_name: 例如 'facebook/musicgen-medium'
            device: 'cuda' 或 'cpu'
            dtype: 'float16' / 'bfloat16' / 'float32'
            lm_ckpt_path: 你用 MusicGenSolver 訓練出來的 LM checkpoint 路徑（可選）
            gen_cfg: GenerationConfig，沒給就用預設
        """
        self.device = device
        self.dtype = dtype
        self.gen_cfg = gen_cfg or GenerationConfig()

        print(f"[INFO] Load base MusicGen model: {base_model_name}")
        # 1. 讀取官方預訓練模型（含 LM + EnCodec）
        self.model = BeamSearch.get_pretrained(base_model_name, device=device)
        print(type(self.model))

        # 2. dtype 設定
        # if dtype == "float16":
        #     self.model = self.model.to(torch.float16)
        # elif dtype == "bfloat16":
        #     self.model = self.model.to(torch.bfloat16)
        # else:
        #     self.model = self.model.to(torch.float32)

        # 3. 如果有給自訂 LM 權重，就把 LM 換掉
        if lm_ckpt_path is not None:
            self._load_custom_lm_weights(lm_ckpt_path)

        # 4. 設定生成參數
        self.apply_generation_config()

    # ====== 這裡教你怎麼 load 你自己的 LM 權重 ======
    def _load_custom_lm_weights(self, lm_ckpt_path: str):
        """
        從 LM checkpoint 載入權重，覆蓋掉 MusicGen 裡的 self.lm

        預期 checkpoint 結構範例：
            ckpt = torch.load(path)
            ckpt["best_state"]["model"]  # MusicGenSolver 存的 LM model state_dict
        如果你的檔案格式不一樣，可以在這裡改。
        """
        print(f"[INFO] Loading custom LM weights from: {lm_ckpt_path}")
        ckpt = torch.load(lm_ckpt_path, map_location="cpu")

        if "best_state" in ckpt and "model" in ckpt["best_state"]:
            lm_state = ckpt["best_state"]["model"]
        elif "model" in ckpt:
            lm_state = ckpt["model"]
        else:
            # 真的不一定長這樣，如果有問題你就 print(ckpt.keys()) 看一下
            raise RuntimeError(
                f"Cannot find LM weights in checkpoint keys: {list(ckpt.keys())}"
            )

        # 假設架構相容：MusicGen.lm 跟你當初用 MusicGenSolver 訓練的 LMModel 一樣
        missing, unexpected = self.model.lm.load_state_dict(lm_state, strict=False)
        print(f"[INFO] Loaded LM state_dict with strict=False")
        if missing:
            print(f"[WARN] Missing keys in LM: {missing[:20]} ...")
        if unexpected:
            print(f"[WARN] Unexpected keys in LM: {unexpected[:20]} ...")

    # ====== 這裡把 GenerationConfig 套進 model 的設定中 ======
    def apply_generation_config(self):
        """
        把 GenerationConfig 的設定傳給 MusicGen.set_generation_params
        想改任何 inference 行為，優先來改這裡或 GenerationConfig。
        """
        cfg = self.gen_cfg

        print("[INFO] Apply generation config:", cfg)

        self.model.set_generation_params(
            duration=cfg.duration,
            use_sampling=cfg.use_sampling,
            temperature=cfg.temperature,
            # 讓 0 表示關閉 top-k / top-p，交給 audiocraft 自己處理
            top_k=cfg.top_k,          # 例如 250 或 0
            top_p=cfg.top_p,          # 例如 0.0 或 0.95
            cfg_coef=cfg.cfg_scale,
            two_step_cfg=cfg.two_step_cfg,
        )

    # ====== 封裝一個簡單的文字→音樂生成 ======
    def generate_from_texts(self, prompts: List[str]):
        """
        根據文字 prompt 生成音樂。

        Returns:
            List[Tensor]: 每個元素 shape 為 [C, T]
        """
        # self.model.eval()
        with torch.no_grad():
            wavs = self.model.generate(prompts)
        return wavs

    @property
    def sample_rate(self) -> int:
        return self.model.sample_rate

    # ====== 快速存成 wav 檔 ======
    def save_wavs(self, wavs: List[torch.Tensor], prefix: str = "sample"):
        """
        把生成結果存成 wav 檔。
        """
        for i, w in enumerate(wavs):
            audio_write(
                f"{prefix}_{i}",
                w.cpu(),
                self.sample_rate,
                strategy="loudness",
            )
            print(f"[INFO] Saved: {prefix}_{i}.wav")


# ========== CLI 測試用 ==========
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base_model",
        type=str,
        default="facebook/musicgen-medium",
        help="預訓練 MusicGen 模型名稱（或本地權重名）",
    )
    parser.add_argument(
        "--lm_ckpt",
        type=str,
        default=None,
        help="你用 MusicGenSolver 訓練好的 LM checkpoint 路徑（可選）",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=250)
    parser.add_argument("--top_p", type=float, default=0.0)
    parser.add_argument("--cfg_scale", type=float, default=3.0)
    parser.add_argument(
        "--prompt",
        type=str,
        default="a happy pop song with electronic drums",
        help="生成用的文字 prompt",
    )
    parser.add_argument("--output_prefix", type=str, default="musicgen_sample")
    return parser.parse_args()


def main():
    args = parse_args()

    gen_cfg = GenerationConfig(
        duration=args.duration,
        use_sampling=True,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        cfg_scale=args.cfg_scale,
    )

    runner = MusicGenRunner(
        base_model_name=args.base_model,
        device=args.device,
        dtype=args.dtype,
        lm_ckpt_path=args.lm_ckpt,
        gen_cfg=gen_cfg,
    )

    prompts = [args.prompt]
    wavs = runner.generate_from_texts(prompts)
    runner.save_wavs(wavs, prefix=args.output_prefix)


if __name__ == "__main__":
    main()