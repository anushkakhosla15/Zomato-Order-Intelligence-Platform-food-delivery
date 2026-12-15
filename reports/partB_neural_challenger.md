# Neural cancellation challenger

## Architecture and checks

Input width 30, two hidden layers with batch normalisation, ReLU and Kaiming initialisation. Both parameter counts equal 4289. Best checkpoint logits reproduced within 1e-6. Early-stop patience 8; run ended at epoch 21 with 8 stale epochs.

## Training

| Epoch | Mean loss | Validation PR-AUC | Learning rate |
| --- | --- | --- | --- |
| 1 | 1.30961 | 0.188842 | 0.001 |
| 2 | 1.15894 | 0.231321 | 0.001 |
| 3 | 1.10668 | 0.238039 | 0.001 |
| 4 | 1.07092 | 0.250415 | 0.001 |
| 5 | 1.04082 | 0.26063 | 0.001 |
| 6 | 1.01988 | 0.266587 | 0.001 |
| 7 | 1.00395 | 0.264778 | 0.001 |
| 8 | 0.982604 | 0.266721 | 0.001 |
| 9 | 0.966555 | 0.272275 | 0.001 |
| 10 | 0.953348 | 0.273749 | 0.001 |
| 11 | 0.943452 | 0.271962 | 0.001 |
| 12 | 0.926008 | 0.269516 | 0.001 |
| 13 | 0.91255 | 0.274778 | 0.001 |
| 14 | 0.897671 | 0.265713 | 0.001 |
| 15 | 0.887801 | 0.264773 | 0.001 |
| 16 | 0.874243 | 0.265849 | 0.001 |
| 17 | 0.85975 | 0.260437 | 0.0001 |
| 18 | 0.841325 | 0.262357 | 0.0001 |
| 19 | 0.839346 | 0.259628 | 0.0001 |
| 20 | 0.839155 | 0.259626 | 0.0001 |
| 21 | 0.834918 | 0.261108 | 1e-05 |

## Test comparison

| Model | Threshold | PR-AUC | Recall | Precision | INR per 1,000 |
| --- | --- | --- | --- | --- | --- |
| Stage 2 | 0.1 | 0.333037 | 0.579618 | 0.211137 | 5443.14 |
| MLP | 0.68 | 0.30271 | 0.496815 | 0.246057 | 5461.96 |

Serve the Stage 2 logistic model. It has higher test PR-AUC (0.333 versus 0.303), lower estimated cost (INR 5,443.14 versus INR 5,461.96 per 1,000 orders), and simpler operational explanations. The cost difference is small, and the neural threshold was chosen on a smaller validation sample.
