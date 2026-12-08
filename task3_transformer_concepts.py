
import numpy as np
import matplotlib.pyplot as plt
import torch
from transformers import pipeline

np.random.seed(42)

X = np.random.rand(4, 8)

Wq = np.random.rand(8, 8)
Wk = np.random.rand(8, 8)
Wv = np.random.rand(8, 8)

Q = X @ Wq
K = X @ Wk
V = X @ Wv

scores = Q @ K.T / np.sqrt(8)

def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

attention_weights = softmax(scores)
output = attention_weights @ V

print("\nSINGLE-HEAD SELF ATTENTION")
print("=" * 60)
print("Attention weights (4x4):")
print(attention_weights)
print("\nRow sums:")
print(attention_weights.sum(axis=1))
print("\nAttention output:")
print(output)

Wq1 = np.random.rand(8, 4)
Wk1 = np.random.rand(8, 4)
Wv1 = np.random.rand(8, 4)

Wq2 = np.random.rand(8, 4)
Wk2 = np.random.rand(8, 4)
Wv2 = np.random.rand(8, 4)

Q1 = X @ Wq1
K1 = X @ Wk1
V1 = X @ Wv1

Q2 = X @ Wq2
K2 = X @ Wk2
V2 = X @ Wv2

head1 = softmax(Q1 @ K1.T / np.sqrt(4)) @ V1
head2 = softmax(Q2 @ K2.T / np.sqrt(4)) @ V2

concatenated = np.concatenate((head1, head2), axis=1)

Wo = np.random.rand(8, 8)
multi_head_output = concatenated @ Wo

print("\nMULTI-HEAD ATTENTION")
print("=" * 60)
print("Head 1:")
print(head1)
print("\nHead 2:")
print(head2)
print("\nConcatenated shape:", concatenated.shape)
print("Output projection shape:", multi_head_output.shape)
print("Multi-head output:")
print(multi_head_output)

def positional_encoding(position, dimension):
    encoding = np.zeros((position, dimension))

    for pos in range(position):
        for i in range(dimension):
            angle = pos / (10000 ** ((2 * (i // 2)) / dimension))

            if i % 2 == 0:
                encoding[pos, i] = np.sin(angle)
            else:
                encoding[pos, i] = np.cos(angle)

    return encoding

pos_encoding = positional_encoding(10, 8)

print("\nPOSITIONAL ENCODING")
print("=" * 60)
print(pos_encoding)

plt.figure(figsize=(8, 5))
plt.imshow(pos_encoding, cmap="viridis", aspect="auto")
plt.colorbar()
plt.xlabel("Dimension")
plt.ylabel("Position")
plt.title("Sinusoidal Positional Encoding")
plt.savefig("positional_encoding.png")
plt.show()

print("\nBERT FILL-MASK EXAMPLE")
print("=" * 60)

try:
    fill_mask = pipeline(
        "fill-mask",
        model="google-bert/bert-base-uncased"
    )

    result = fill_mask("Artificial intelligence is [MASK].")

    for item in result[:3]:
        print(item["sequence"], item["score"])

except Exception as error:
    print("BERT example could not run:", error)

print("\nGPT-2 TEXT GENERATION")
print("=" * 60)

try:
    generator = pipeline(
        "text-generation",
        model="openai-community/gpt2"
    )

    result = generator(
        "Artificial intelligence is",
        max_new_tokens=40,
        num_return_sequences=1,
        pad_token_id=50256
    )

    print(result[0]["generated_text"])

except Exception as error:
    print("GPT-2 example could not run:", error)

print("\nTRANSFORMER CONCEPTS")
print("=" * 60)

concepts = [
    "Encoder-only models such as BERT understand input text and are useful for classification.",
    "Decoder-only models such as GPT generate text one token at a time.",
    "Transformers use attention to understand relationships between tokens.",
    "Self-attention allows tokens to interact with other tokens in a sequence.",
    "Transformers process tokens in parallel during training, unlike traditional RNNs.",
    "Transformers handle long-range relationships better and scale effectively with large datasets."
]

for line in concepts:
    print(line)

print("\nTASK 3 COMPLETED")
