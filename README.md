# Replication Package

## Contents

* `data/eval/` – evaluation JSON files (`eval_clones.json`, `eval_clones_atcoder.json`, `eval_clones_scb.json`)
* `data/train/` – training JSONL files (`all_clones.json`, `all_clones2.json`)
* `deepseek/` – Google Colab notebooks for DeepSeek:

  * `evalDeepSeek.ipynb`
  * `exampleUsageDeepSeek.ipynb`
  * `finetuneDeepSeek.ipynb`
  * `evalNonFinetunedDeepSeek.ipynb`
* `qwen/` – Google Colab notebooks for Qwen3:

  * `evalQwen3.ipynb`
  * `exampleUsageQwen.ipynb`
  * `finetuneQwen3.ipynb`

## Getting Started

Important Disclosure: The scripts rely on private Hugging Face repositories and will function only once those repositories are made public.

All the scripts are Google Colab notebooks. Meaning that you simply need to open the desired `.ipynb` in Colab and run all cells to get it to work.

> **Note:** All scripts are provided as Google Colab notebooks for easy execution, however some scripts will require minor changes mentioned later.

To start off, you need to set up a Hugging Face dataset repository, where you then insert the `data` package within. That way you will only need to alter the `user` field in every URL path within the scripts, and change it with the user that has the dataset saved.

Additionally, you need to designate Hugging Face user account  where the models will be saved. Then you will only need to update this `user` field to your own username in every script.

### Prerequisites
First, set up a Hugging Face dataset repository and place the data package inside it. This allows you to simply update the user field in each URL path, replacing it with the username associated with the dataset.
* A Google Collaborate Account (preferably a pro account)
* A Weights & Biases account
* A Hugging Face account

## Datasets

The training datasets and evaluation were a combination of many different datasets to create a variety of true and false clones.

Notably though, for true clones the evaluation and training dataset was created from the following sources:

- **GPTCloneBench** and **CodeSearchNet** (Train and Eval): CodeSearchNet was used to create false examples.
- **SemanticCloneBench** (Eval)
- **AtCoder** (Eval)

To preprocess the data, we simply ran the following functions:
```python
import re

def normalize_java(code: str) -> str:
    code = re.sub(r"(?s)/\*.*?\*/", "", code)
    code = re.sub(r"//.*?\n", "\n", code)
    code = re.sub(r'\s+', ' ', code).strip()
    return code

def normalize_python(code: str) -> str:
    code = re.sub(r"#.*", "", code)
    code = re.sub(r'\s+', ' ', code).strip()
    return code
```

We then split the normalized files and sort them as json entries in `.jsonl` files.


## Original Setup

For training and evaluation, a Google Colab Pro+ subscription was used, with access to a variety of GPU's, we used the L4 GPU whenever possible to save computational credits. When the L4 was inefficient the A100 GPU was used instead.

For more information refer to the paper.
## Fine-Tuning

> **Colab Execution:** For running the fine-tuning script, all you need to do is run the Google colab finetuning `.ipynb` files in this repository, you will first need to make some changes to the script listed below.
>
> **Secret Setup for Fine-Tuning:** To run the scripts, you first need to add your Hugging Face and Weights & Biases tokens in Colab as secrets:
>
> 1. Open the Colab notebook’s **Secrets** tab (with the key icon) in the left sidebar.
> 2. Press **+ Add a new secret**.
> 3. Enter `HF_TOKEN` as the **Name** and your Hugging Face access token as the **Value**.
> 4. Add another token; `wandbs` as the **Name** and your Weights & Biases access token as the **Value**.
>
> In your fine-tuning notebook, include and execute the following setup snippet to load secrets and initialize your environment:
>
> ```python
> from unsloth import FastLanguageModel
> from huggingface_hub import login
> from google.colab import userdata
>
> hugging_face_token = userdata.get('HF_TOKEN')  # include your own Hugging Face token here
>
> import torch
> from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig
>
> # Log in to Hugging Face
> login(hugging_face_token)
>
> # Log into Weights & Biases
> import wandb
> wandb.login(key=userdata.get('wandbs'))  # include your own W&B token here
>
> run = wandb.init(
>     project='Fine-tune-DeepSeek-R1-Distill-Llama-8B',
>     job_type="training",
>     anonymous="allow"
> )
> ```

### Adapter Repo Setup

> Also change the following lines by creating your own adapter repository on Hugging Face to save your LoRA adapter:

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Load base model tokenizer
tok = AutoTokenizer.from_pretrained("unsloth/DeepSeek-R1-Distill-Llama-8B")

# Wrap with your adapter repo
model1 = PeftModel.from_pretrained(
    model,
    "username/DeepSeek-8B-cc",  # your fine‑tuned adapter repo
    device_map="auto"
)
```
### Configuration of Hyperparameters

The hyperparameters are defined within the finetuning notebooks, change these to suit your needs.
#### Training Arguments

| Variable                      | Description                           | Default               |
| ----------------------------- | ------------------------------------- | --------------------- |
| `per_device_train_batch_size` | Batch size per device                 | 2                     |
| `gradient_accumulation_steps` | Number of gradient accumulation steps | 4                     |
| `learning_rate`               | Initial learning rate                 | 2e-4                  |
| `weight_decay`                | Weight decay coefficient              | 0.01                  |
| `lr_scheduler_type`           | Learning rate scheduler               | linear                |
| `num_train_epochs`            | Number of training epochs             | 10                    |
| `warmup_steps`                | Number of warmup steps                | 5                     |
| `logging_steps`               | Logging frequency (in steps)          | 50                    |
| `seed`                        | Random seed for reproducibility       | 3407                  |

#### LoRA Adapter Settings

| Variable                     | Description                   | Default                                                                        |
| ---------------------------- | ----------------------------- | ------------------------------------------------------------------------------ |
| `r`                          | LoRA rank                     | 16                                                                             |
| `target_modules`             | Modules to apply LoRA         | \[`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`] |
| `lora_alpha`                 | LoRA scaling factor           | 16                                                                             |
| `lora_dropout`               | LoRA dropout probability      | 0.1                                                                            |
| `use_gradient_checkpointing` | Enable gradient checkpointing | unsloth                                                                        |
| `random_state`               | Random seed for adapter       | 3407                                                                           |

---
