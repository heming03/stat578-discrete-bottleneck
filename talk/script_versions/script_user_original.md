# STAT 578 Final Project — Presentation Script

**What Does a Network Learn to See When It Can Say Only One Word?**

November 18, 2026

---

## Slide 1 — Title

Hi everyone. Today, I'll talk about a paper where two neural networks learn to communicate about images using a language they develop from scratch.

I'll first explain the paper and its main findings. Then I'll introduce my research question and show what I found in my experiments.

## Slide 2 — Describe a Picture with One Word

Let me start with a simple game.

Imagine I show you a picture, and you're only allowed to describe it using one word. You have about 2,000 possible words, but none of them has a predefined meaning.

Your friend sees 128 candidate pictures and has to figure out which one you're referring to.

[Point to the highlighted target.]

Nobody tells you what the words should mean. The only feedback is whether your friend picks the correct picture.

If you play this game repeatedly, you might eventually develop a shared communication system.

That's essentially what Dessì and colleagues studied in their 2021 NeurIPS paper. They replaced the players with neural networks and trained them on ImageNet.

The connection to self-supervised learning is that the networks learn without image labels, by matching different views of the same image, much like SimCLR.

And surprisingly, the Sender also learns useful visual representations.

## Slide 3 — The Referential Game

Here's how the game works.

The Sender is a neural network with a CNN backbone. It sees one randomly augmented view of a target image and produces a message using one symbol from a vocabulary of size V.

In the original paper, V is 2,048.

The Receiver is another neural network. It gets the message and 128 candidate images: one correct target and 127 distractors from the same batch.

The Receiver converts the message into a vector and uses its CNN to extract features from each candidate image.

It then computes cosine similarities and predicts which image is the target.

The loss is simply the cross-entropy loss for identifying the correct candidate.

Both networks start from random initialization. There are no pretrained visual features or image class labels.

The training signal comes entirely from identifying the correct image, and backpropagation updates both networks.

## Slide 4 — What Makes the Setup Unusual

There are four important aspects of this setup.

First, both CNNs start from random weights, without pretraining.

Second, the authors use roughly 1.3 million ImageNet training images without their class labels.

Third, each game includes 127 distractors, so the message must distinguish the target from many alternatives.

Finally, the Sender and Receiver see different randomly augmented views of the same target.

That last point is especially important because it changes which visual features are useful for communication.

The paper asks two questions: Can the networks develop a successful communication protocol? And what visual representations do they learn along the way?

## Slide 5 — Two Random Views of One Picture

Let's focus on data augmentation.

The Sender and Receiver see independently augmented versions of the same image.

These augmentations include random cropping, color changes, and blur, similar to SimCLR.

[Point to the different views of the beagle.]

This makes simple pixel matching less reliable.

For example, the Sender might see a bright crop of the dog, while the Receiver sees a darker version with a different crop.

To match them, the networks need features that remain relatively stable across these transformations.

The paper tests this using Gaussian noise images.

Without augmentation, the networks still achieve about 43% accuracy on pure noise in the no-sharing configuration, compared with less than 1% by chance.

With augmentation, accuracy drops to chance level.

This suggests that augmentation discourages certain low-level matching shortcuts. It doesn't guarantee semantic understanding, but it changes what the networks learn to rely on.

## Slide 6 — SimCLR with a Word in the Middle

This should look familiar from Mini-Project I.

SimCLR takes two augmented views of the same image and maps them into continuous vectors.

It uses a contrastive loss to make the matching views more similar than other examples in the batch.

The referential game uses a similar matching objective.

The key difference is how one view is represented.

In SimCLR, both views produce continuous visual embeddings that are compared directly.

In the communication game, the Sender first converts its visual representation into a message. The Receiver compares the message embedding with the candidate image embeddings.

So conceptually, this is contrastive learning with a communication channel in the middle.

After training, I can evaluate the Sender's CNN just like an SSL encoder: freeze the backbone and train a linear probe on its features.

## Slide 7 — A Word Has No Gradient

There's one technical challenge.

Choosing a discrete symbol involves an argmax operation, which doesn't provide useful gradients for standard backpropagation.

So it's difficult to train the Sender directly from the Receiver's loss.

The original paper uses Gumbel-Softmax to address this.

During training, the Sender produces scores for the symbols, adds Gumbel noise, and applies a temperature-scaled Softmax.

This gives a continuous, differentiable approximation to categorical sampling.

At test time, the Sender instead chooses one hard symbol.

[Point to the training and test messages.]

The important distinction is that during training, the Receiver receives a continuous vector rather than a strictly discrete symbol.

This means the training channel can potentially carry more information than the final discrete message.

That difference motivates my research question.

## Slide 8 — A Word Is a Group of Pictures

Another way to think about the communication system is as a grouping mechanism.

If the Sender can choose from V symbols, each image is assigned to one of V possible groups.

With a small vocabulary, many images must share a symbol.

With a larger vocabulary, the Sender can distinguish more groups.

[Point to the illustration.]

These groups are only examples. They don't necessarily correspond to actual object categories.

In the paper, some learned symbols correspond to recognizable patterns, such as birds on branches or dogs indoors.

The main point is that vocabulary size controls how finely the Sender can distinguish images through its messages.

That's the parameter I vary in my project.

## Slide 9 — The Game Works

Now let's look at the original paper's results.

With 128 candidates, random guessing gives about 0.8% accuracy.

The trained networks reach 81.5% on ImageNet validation images.

They also achieve 72% on an evaluation set containing 80 categories that were not included in training.

The Sender uses 2,042 of its 2,048 available symbols.

So the networks clearly learn an effective communication protocol that also works on some unseen categories.

But successful communication is only part of the story.

For SSL, the more important question is what the CNN learns from this task.

## Slide 10 — A Vision System Appears on the Side

This is the original paper's most relevant finding for my project.

The networks were trained to communicate, not to predict image categories.

But after training, the authors freeze the Sender's CNN and train a linear classifier on its features.

On ImageNet, the linear probe reaches 59.0%.

For comparison, SimCLR reaches 60.6%, and the supervised reference reaches 76.5%.

The communication-trained model is also within roughly one or two percentage points of SimCLR on three other benchmarks.

So even without class labels during pretraining, the Sender learns features that are useful for downstream classification.

This suggests that the communication game can serve as a self-supervised representation learning task.

But it raises another question: how much does the communication bottleneck itself affect the learned representation?

## Slide 11 — What the Paper Leaves Open

This brings me to my research question.

The curve on the left shows a theoretical upper bound on game accuracy, assuming 128 candidates and one strictly discrete message.

If two candidates share the same symbol, even a perfect Receiver may not be able to distinguish them.

With 2,048 symbols, the bound is about 97%.

With 128 symbols, it's around 63%.

And with just four symbols, it's about 3%.

The original paper only studied vocabulary sizes from 512 to 4,096, all larger than the candidate set.

It also used a continuous Gumbel-Softmax relaxation during training.

So the original experiments don't fully tell us what happens when communication is genuinely discrete and severely capacity-limited.

That's what I wanted to investigate.

**If the Sender can use only a few symbols, what does its CNN still learn, and how much of that information can a linear classifier recover?**

## Slide 12 — My Version: Small and Controllable

To investigate this, I use a smaller, controlled setup.

I train two ResNet-18 networks from scratch on CIFAR-10, without using class labels during pretraining.

I keep 128 candidates per game and vary vocabulary size from four to 2,048.

Unlike the original paper's relaxed training, I use a hard-forward straight-through estimator.

The Receiver gets a hard one-hot symbol during the forward pass, while gradients are approximated using Softmax during backpropagation.

This enforces a genuinely discrete communication channel during training.

After pretraining, I freeze the Sender's backbone and evaluate its features using a supervised linear probe.

I also use two reference points.

A randomly initialized backbone reaches 43.2% accuracy.

My continuous-message baseline reaches 78.4%.

The continuous baseline uses the same communication game, but without the single-symbol bottleneck.

These give me useful reference points for evaluating the effect of the discrete channel.

## Slide 13 — The Vocabulary Is a Dial

My first finding is that vocabulary size has a substantial effect on the learned representation.

With only four symbols, linear-probe accuracy is 46.5%.

With 2,048 symbols, it increases to 70.2%.

The four-symbol model is only slightly better than the untrained backbone.

But the 2,048-symbol model recovers a large part of the improvement toward the continuous-message baseline.

[Point to the curve.]

One interesting observation is that ten symbols are enough in principle to assign a separate code to each CIFAR-10 class.

But the linear probe continues improving well beyond ten symbols.

From ten to 2,048, I observe roughly 15 percentage points of improvement.

So the number of classes alone cannot explain the trend.

I also tested several explanations involving game difficulty and gradient dimensionality, but none fully explains the results.

There's another important distinction.

With 128 symbols, game accuracy is only about 18%, while the Sender backbone reaches roughly 67% linear-probe accuracy.

So the game can have low absolute accuracy while still producing useful visual features.

Game accuracy and representation quality are related, but they measure different things.

## Slide 14 — Words and Bits

My second finding concerns message format.

So far, the Sender has chosen one symbol from a vocabulary of size V.

I also tested another discrete format: messages consisting of k binary bits.

Each bit is a yes-or-no choice, and the forward message is still discrete.

For example, one symbol out of 256 possibilities has a maximum capacity of eight bits, just like an eight-bit message.

[Point to the two formats.]

The interesting part is how the two formats scale.

With a single symbol, linear-probe accuracy initially improves as vocabulary size grows, but then plateaus near 70%.

With multi-bit messages, accuracy continues improving as the number of bits increases.

At lower capacities, single-symbol messages actually perform slightly better.

But at around 16 bits of nominal capacity, the multi-bit model performs better in my 100-epoch experiments.

However, this needs a careful interpretation.

The comparisons are not fully capacity-matched across the entire range, especially at larger bit counts.

And when I trained longer, the difference at 16 bits became smaller or reversed.

So I can't conclude that multi-bit messages are inherently better.

What I observe is that the two formats show different learning behavior under the tested training budgets.

Why that happens remains an open question.

## Slide 15 — Takeaways

Let me summarize three main points.

First, Dessì showed that a communication game can produce useful visual representations without class labels, with linear-probe performance close to SimCLR.

Second, in my experiments, making the communication channel strictly discrete and reducing vocabulary size substantially reduces the Sender's representation quality.

Linear-probe accuracy increases from 46.5% with four symbols to 70.2% with 2,048 symbols.

Third, message format and optimization also appear to matter.

Single-symbol messages reach a plateau within the tested range, while multi-bit messages continue improving with longer messages.

But I haven't fully explained that difference yet.

There are also limitations. I used CIFAR-10, relatively small CNNs, and a limited number of seeds for some experiments.

Next, I want to examine longer training, stronger capacity-matched comparisons, and whether these patterns extend to other datasets.

The main takeaway is that the communication channel used during SSL training can shape the visual representation the network learns.

## Slide 16 — Questions

Thank you. I'm happy to take questions.

---

# Backup Slides — Only If Asked

## Slide 17 — The Paper's Own Ablations

The original paper also studied vocabulary size and the number of distractors.

On the left, increasing vocabulary size from 512 to 2,048 improves game accuracy, but increasing it further doesn't help.

The best performance is around 2,048 symbols.

On the right, the authors change the number of distractors used during training, but evaluate every model on the same 128-candidate test.

With one training distractor, test accuracy is 7.3%.

With 127 distractors, it reaches 81.5%.

This suggests that the difficulty of the contrastive task matters for learning an effective communication protocol.

However, these experiments focus on game accuracy rather than downstream representation quality.

## Slide 18 — Retained, and Accessible?

Here, I distinguish between what information the backbone retains and how easily that information can be accessed.

After training, I freeze the Sender's backbone, which produces a 512-dimensional feature vector for each CIFAR-10 image.

Then I evaluate those features using three methods.

A linear probe tests what a simple linear classifier can predict.

An MLP probe uses a more flexible nonlinear classifier.

And k-nearest neighbors checks whether nearby features tend to belong to the same class.

If the MLP performed much better than the linear probe, that would suggest some class information is easier to recover using a nonlinear reader.

But in my experiments, the MLP doesn't meaningfully improve on the linear probe at either four or 2,048 symbols.

So the gap isn't explained simply by choosing a linear classifier instead of this particular nonlinear one.

This doesn't prove the missing information is completely absent, but it suggests that the narrow-channel backbone learns less useful features under these evaluation methods.

## Slide 19 — Three Explanations, Three Tests

I considered three explanations for why linear-probe accuracy improves with vocabulary size.

First, class capacity.

CIFAR-10 has ten classes, so perhaps ten symbols should be enough.

But accuracy keeps improving beyond ten symbols, gaining roughly 15 points by V equal to 2,048.

So the number of classes alone doesn't explain the trend.

Second, game difficulty.

With fewer symbols, more candidates share the same symbol, making the game harder.

To test this, I changed the number of candidates while keeping vocabulary size fixed.

The backbone's performance changed much less than expected if game difficulty alone were responsible.

In my analysis, predicting probe accuracy from V gives an average error of about 0.8 points, compared with 2.8 points when using V divided by N.

Third, gradient dimensionality.

A V-way Softmax has at most V minus one independent local output directions.

I compared the discrete message with a continuous channel having a comparable output dimension.

At V equal to four, the continuous model reaches about 71% linear-probe accuracy, compared with about 48% for the discrete model, on the same two seeds.

So output dimensionality alone is also insufficient.

These experiments challenge several simple explanations, but they don't identify the complete causal mechanism.

## Slide 20 — The Ceiling and Two Bounds

This slide explains the theoretical communication bound.

Suppose the Sender sends one symbol from a vocabulary of size V, and the Receiver identifies a target among N independently sampled candidates.

If multiple candidates receive the same symbol, even an ideal Receiver can't always distinguish them.

The key idea is to count the number of distinct symbols appearing among the N candidates.

Under the assumptions of the bound, the expected number of distinct symbols divided by N gives an upper bound on identification accuracy.

Uniform symbol usage maximizes this bound.

For N equal to 128, the theoretical bounds are approximately 3.1%, 7.8%, 24.6%, 63.4%, 88.6%, and 97.0%, corresponding to V equal to 4, 10, 32, 128, 512, and 2,048.

This makes it possible to interpret game accuracy relative to communication capacity.

I also use two related mathematical observations.

A discrete symbol can carry at most log-base-two V bits, and the Softmax Jacobian has rank at most V minus one.

These constrain the channel and its local gradients, but they don't directly determine the quality of the learned visual representation.

## Slide 21 — Making the Bottleneck Real

One technical challenge was training the Sender with truly discrete messages.

A standard approach is straight-through Gumbel-Softmax: use a hard sample in the forward pass and a relaxed gradient in the backward pass.

But in my experiment with 2,048 available symbols, this approach collapsed to only nine used symbols after ten epochs.

I also tested relaxed Gumbel-Softmax.

It achieved roughly 80% communication accuracy with soft messages during training, but only around 30% when evaluated using hard symbols.

This large gap shows that the continuous relaxation can carry information that isn't preserved by the discrete message.

My final training setup uses deterministic hard argmax in the forward pass and a Softmax surrogate gradient in the backward pass.

I also add a balance loss to encourage broader vocabulary usage.

After 20 epochs, this setup uses 303 symbols and achieves 68% hard-message game accuracy.

I use the same training approach across vocabulary sizes.

## Slide 22 — More Bits: Up to 128

I extended the multi-bit experiments beyond the main figure.

At 32 bits, linear-probe accuracy reaches 77.3%.

At 64 bits, it reaches 78.3%.

At 128 bits, it reaches 78.6%.

The continuous-message baseline reaches 78.4%.

So in my 100-epoch experiments, 32 to 64 binary message bits are enough to approach the continuous baseline's observed performance.

These results use two seeds per point.

However, the larger bit messages don't have capacity-matched one-word counterparts.

I also trained a 65,536-word model and a 16-bit model for 200 epochs, using one seed each.

The word model reached 72.9%, compared with 72.5% for the bit model.

So the difference at 100 epochs may partly reflect training speed rather than an inherent advantage of binary messages.

I haven't yet completed the corresponding 200-epoch comparison at 32 bits.

## Slide 23 — The Gradient Estimator Matters Too

I also found that the gradient estimator matters.

At 128 bits, a plain identity straight-through gradient gives 69.7% linear-probe accuracy.

My Softmax-based estimator reaches 78.6%.

A clipped identity estimator, which stops passing gradients when a bit is far from its threshold, reaches 79.2%.

All three methods use discrete forward messages.

So the difference isn't simply whether the communication channel is discrete.

How gradients are approximated during training also matters.

In these experiments, the balance loss doesn't improve the multi-bit results.

These numbers are means across two seeds.

I haven't fully explained why the plain identity estimator performs worse, so I treat this as an optimization finding rather than a settled mechanism.

## Slide 24 — Augmentation Sets What Is Learned

Finally, I investigated the role of augmentation.

My main experiments use SimCLR-style augmentation, including color jitter.

That means two views of the same image can have substantially different colors.

I compared this with a simpler setup using cropping and horizontal flipping, without color jitter.

Across the tested communication channels, linear-probe accuracy dropped by roughly 17 to 29 percentage points.

Some single-symbol configurations even performed at or below the untrained backbone baseline.

This reinforces an important SSL idea: augmentation affects which information remains useful for the training task.

Before running these experiments, I wrote down four predictions, and three were not supported.

For example, I expected the game to become easier without color jitter, but it didn't.

I still don't know exactly which visual features the crop-only models rely on.

These results suggest that augmentation and communication bottlenecks interact, and that understanding the interaction requires more work.

---

**End of Presentation Script**
