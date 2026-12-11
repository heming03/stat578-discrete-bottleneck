# Questions to expect after the talk (first version, 2026-11-15)

Study notes for Heming, not for the slides. The answers are short on purpose: say them in your own words, and check each number
against `../report/superseded/numbers.json` before you quote it. Items marked **[update]** depend on runs that were still going on the day
this was written.

## About the base paper (Dessì, Kharitonov and Baroni, NeurIPS 2021)

**What did the paper do?** Two ResNet-50s trained from scratch on ImageNet play a referential game. The Sender sees one image
and sends one symbol out of 2048; the Receiver sees 128 candidate images (the target and 127 others from the batch) and has to
pick the target. After 100 epochs the game accuracy is 81.5% on ImageNet validation images and 72.0% on 80 categories never
seen in training (chance 0.8%). The Sender's frozen backbone gets 59.0% in a linear probe on ImageNet, against 60.6% for
SimCLR and 76.5% for a supervised network. They use 2042 of the 2048 symbols.

**Why is the channel in the paper not really discrete?** They train with the Gumbel-Softmax relaxation at temperature 5, so in
training the Receiver gets a soft vector over the vocabulary, and only at test time is the symbol the argmax. So the training
signal passes through a continuous message, which can carry more than log V nats. That is the "leak" of our Section 5.5.

**What is the smallest vocabulary they tried?** 512 (accuracies 68.8, 76.3, 81.5, 81.5, 77.7% for 512 to 4096). All their
vocabularies are well above the 128 candidates, so the regime V < N was not explored; they list single-symbol messages and
compositional messages as future work.

## About our design

**Why does V < N matter?** If V is smaller than the number of candidates N, several candidates carry the target's symbol and
even a perfect Receiver cannot always win. Giving the Receiver the Sender's private noise makes the candidates' symbols i.i.d.,
and then the best Receiver picks uniformly among the candidates that match the message, so the accuracy is at most
A(p, N) = (1/N) * sum_v [1 - (1 - p_v)^N], where p_v is the probability of symbol v, and that is at most A(V, N), its value for
uniform use. For N = 128 this ceiling is 3.1, 7.8, 24.6, 63.4, 88.6 and 97.0% at V = 4, 10, 32, 128, 512, 2048. Proof: Section 4
of the report; be able to redo it.

**Why a linear probe, k-NN and an MLP probe?** The linear probe measures how much a linear reader can get (accessibility), k-NN
how well neighbours share the class (neighbourhood structure), and an MLP probe asks whether a more flexible reader finds more.
In our runs the MLP gains at most 0.2 points over the linear probe (67 hard-channel runs), so a narrow channel does not
hide information from a linear reader: it changes how much the backbone retains.

**What is the effective vocabulary?** exp of the entropy of the symbol frequencies on the test set. It is an outcome of
training, not something we set (a post-treatment variable), so a relation between it and the backbone is an association unless
the training intervenes on it, which the balance weight and the bit sweep do.

**Why not use the standard Gumbel-sampled straight-through estimator?** We tried it: after 10 epochs at V = 2048 the Sender
used 9 symbols, so the channel collapsed. The relaxed version leaks (80% training accuracy, 30% with hard symbols at test).
Our recipe takes the argmax in the forward pass, the softmax Jacobian in the backward pass, and adds a balance loss
V * sum_v f_v P_v of the kind used for expert routing. It uses 303 symbols after 20 epochs at V = 2048 and we use it for every V.

**Is the balance loss doing the work?** No: with and without it the backbone is the same at V = 4 and 10, and at 128 bits the
effect of the balance loss is +0.1 points while the backward pass is +8.8. At V = 32 without it the Sender collapses to
5 effective symbols, so there it matters for the channel itself.

**Compute?** About half a GPU-hour per run (100 epochs), one run at a time on one GPU. **[update]** the final run count and
total hours are in `../report/superseded/numbers.json` once everything has finished.

## About the results

**Main result in one sentence.** The Sender's linear probe goes from 46.5% (V = 4) to 70.2% (V = 2048), against 43.2% for an
untrained backbone and 78.4% for a continuous message; it flattens near 70%; and what it follows is neither the class capacity,
nor the difficulty of the game, nor the number of gradient directions, but the capacity and the format of the message.

**How were the three accounts rejected?** Class capacity: the probe keeps rising past V = 10 in all five seeds (+10 to +22 points).
Game difficulty: changing N at the same V barely changes the backbone (mean error 0.8 points when predicting from V, 2.8 from
V/N, six comparisons). Gradient directions: a continuous message of V - 1 numbers has the same bound on the gradient rank and
gives 71.1% against 46.5% at V = 4.

**Why do bits go past the one-symbol plateau?** Plot every message format against the information it really carries on the
test images (an entropy; for one symbol, the log of its effective vocabulary). One symbol of V = 2048, 8192, 65536 values
carries 7.8, 9.3 and 11.8 bits (effective vocabulary 223, 630, 3533), so its nominal 16 bits are not what flows, and it stays at
70 to 71%. With the same recipe on each bit, k bits carry k bits and the backbone goes on rising, to the continuous level at
about 32 bits. At equal information the one-hot symbol is ahead at the low end (about +8 points at 5 bits) and the gap is
about +1 at 11.8 bits. So hardness and the straight-through estimator are not the limit. Is the plateau then a failure to
use the vocabulary? We tested it by raising the balance weight (0.03, 0.1, 0.3; one seed each): the Sender then carried up to
14.6 bits (V = 65536, on 50,000 images; 10.9 at V = 2048, 12.6 at V = 8192) and the probe did not rise (70.1, 68.8, 64.1% at
V = 65536 against 70.5% at weight 0.01; 69.9, 70.7, 69.0% at V = 2048 against 70.2%). Of the five runs that gained 2 bits or
more, none gained the 1.5 points we had said an under-use plateau would give; three lost 1.2, 1.7 and 6.4. So the plateau is
not a lack of use. We cannot say why a one-hot code does not turn extra bits into backbone information.
Messages of several symbols with the same number of possible messages lie within about 4 points of the bit curve at the same
information (two seeds each, offsets from -4.0 to +1.7, mostly below); only the pure bit codes at 16 and 32 bits have one seed.
Seen against the number of symbols, the 2^16 set is not monotone: one symbol 70.5%, two 71.4%, four 69.1%, eight 69.0%,
sixteen bits 72.2%, and the dip at four and eight is there in both seeds.

**What about the 9-point effect of the gradient?** With the identity gradient the same 128 bits give 69.7% instead of 78.6%,
although both codes give every test image its own message and a game accuracy of 100%. A 2 x 2 (backward pass by balance loss,
two seeds per cell) puts the whole effect on the backward pass. To test one candidate (the softmax Jacobian silences the bits
that are far from their threshold) we added a third backward pass, the clipped identity of binarised networks: identity inside
|z| <= 1, zero outside. It gives 79.2% at 128 bits (two seeds), with 86 independent bits against 47 for the identity gradient
and 85 for the softmax Jacobian, so a gradient that vanishes for bits far from their threshold is enough. At 9 bits (one seed)
the clipped version gets 63.6%, between the identity (54.1%) and the softmax Jacobian (67.2%), so there masking explains about
three quarters of the 13-point gap. Before the run we had only said the result would lie between 69.7 and 78.6, and that
within 2 points of the softmax value would mean "masking explains most of it". At 128 bits it is 0.5 above the softmax value in
both seeds, a hair outside our bracket and inside the 2-point criterion; do not call the two equal, and do not claim that the
clip is better. What we did not test is why the identity gradient makes the bits redundant.

**Is "capacity in bits" a clean variable?** Only in the bit sweep, where k is set by us. Inside the symbol channel it is the
effective vocabulary, an outcome of training. Across codes neither predicts the backbone well (9 bits use 441 effective
messages and reach 67.2%, V = 512 uses 104 and reaches 69.2%).

**How many seeds, and are the differences real?** Five for the main sweep, the control and the untrained floor; one or two for
the interventions. The spread is heteroscedastic: the standard deviation of the linear probe is 2.7 to 4.2 points at V <= 10 and
0.2 to 0.3 from V = 128 on, so we claim only large effects at small V.

**Is the V = 4 backbone any good?** Barely: 46.5% against 43.2% untrained, and at times below the floor for the MLP probe and
k-NN. Our reading is that a very narrow objective can lower the information a reader can use; this is an interpretation.

**Limits.** CIFAR-10, a ResNet-18, 100 epochs; a design that grew after the first results (the bit controls, the capacity
sweep, the multi-symbol runs were added after seeing earlier runs, and the report says so); one linear-probe protocol.

## Tough questions

**"At equal information the one-hot symbol leads the bits by 8 points at 5 bits. Is that the code or the Receiver?"** We do not
know yet, and it is a fair worry: a bit message is compared with the Receiver's k-dimensional projection (5 dimensions at k = 5),
a symbol goes through an embedding to 128 dimensions. The control that answers it is queued (`embk`: the same bits read through a
learned map to 128 dimensions; k = 3, 5, 9, 16, one linear variant, second seeds at 5 and 9). If the bits then follow the
one-hot curve at 3 to 9 bits, the offset is an interface effect; if not, it is the code. Do not claim either before the runs are
in (about 2026-11-16 evening UTC). The paired comparison with k real numbers, which has the same k-dimensional Receiver, is not
affected: it measures the cost of making the message hard at fixed interface (-17 points at 3 bits, 0 at 128).

**"Is 'carries at most about 12 bits' just the limit of a 10,000-image test set?"** No estimate of an entropy from n images can
exceed log2 n, which is 13.3 bits for 10,000, so we checked it on the 50,000 clean training images (`bitstats.py` writes
`symbol_entropy.json`). For V up to 8192 the two agree to 0.06 bits (V = 2048: 7.78 on test, 7.81 on train; V = 8192: 9.30 and
9.36). For V = 65536 the estimate rises with the sample, 11.8 bits on 10,000 images, 12.0 on 20,000 and 12.1 on 50,000
(Miller-Madow 12.1 and 12.2; 4184 and 5075 distinct symbols), so "about 12 bits" is right to within half a bit, and a Sender
that spread 65,536 symbols evenly would show 16. For bit codes the figure is the sum of the bits' marginal entropies, an upper
bound on the entropy of the code that is exact only for independent bits: 15.9 of 16 and 31.1 of 32 bits are independent in
the sense of the correlation eigenvalues, but 85 of 128 (softmax gradient) and 47 of 128 (identity gradient) are not.

**"Maybe the one-hot Sender just does not spend its vocabulary. Did you push it?"** Yes (`jobs_b11`): the balance weight was
raised from 0.01 to 0.03, 0.1 and 0.3 at V = 65536 (and 0.1 at V = 8192, 0.03, 0.1, 0.3 at V = 2048). The bits carried rose
(V = 65536: 12.2 at 0.01 to 13.4, 14.3, 14.6 on 50,000 images; the 10,000 test images cap the estimate at 13.3 bits, so we
used the larger sample) and the game got easier (91.4% to 93.8-95.6%), but the Sender's linear probe stayed near 70% or fell
(70.1, 68.8, 64.1%). The prediction we wrote down before the runs (the probe gains 1.5 points when the bits gain two) failed.
Caveats to say before being asked: one seed per run; at weight 0.3 the extra information and a strong regulariser act
together, so we cannot separate them; and the 10,000-image estimate would have left the prediction undecidable at V = 65536
(bits gained 0.7 to 1.2), which is why we computed the 50,000-image one afterwards.

**"Isn't that just that more bits carry more information?"** For bits, yes, and that is the point of the sweep. The surprise is
that a single symbol of 65536 values (16 bits nominal) does not follow: 70.6%, the same as 2048 values. So it is not nominal
capacity alone, it is also the format of the message.

**"Does it transfer to ImageNet-scale models?"** We do not know; we did not test it. The base paper's ablation stopped at 512
symbols, so our regime was not covered there.

**"What is new here?"** The regime V < N with a really discrete channel; a diagnosis of why the usual recipes fail (collapse and
leak); the separation of capacity from hardness and from the gradient estimator by bit messages; and the finding that the
choice of straight-through gradient moves the backbone by about 9 points.

**"What would you do next?"** More seeds on the message-format runs, CIFAR-100 and another backbone, and an explanation of why
the softmax Jacobian beats the identity gradient.

## Added for the 15-minute version (2026-11-16)

**"What does the course connection mean concretely?"** Four things from the course appear in the project. The pretext task of Mini-Project 1 (two views must agree) is here "agree through one word". The collapse of Mini-Project 1 and the "existence versus attractiveness" of Mini-Project 2 are the nine-symbol collapse (a protocol that uses few symbols is not a minimiser of the loss, but the optimiser falls into it unless a balance loss intervenes). The habit of judging features by a frozen probe and not by the training loss is how we read the Sender's backbone. And Wang's two papers say that augmentation supplies information that decides what linear separation and k-NN can achieve; we limit the information (small vocabulary) and weaken the augmentation (crop and flip only), and the backbone gets worse in both cases.

**"Did you test Wang's theorem?"** No. Our results are empirical observations in the direction his theory suggests (less information in the training signal, a worse backbone); we do not test his assumptions or his rates.

**"Is the figure with the groups real?"** No, it is a schematic that I drew by hand to explain that one of V words is one of V groups; the slide says so. The real symbol groups are in the paper (Figures 3 and 4 there): the symbols line up with ImageNet categories (nMI 0.58 in their Table 2), but not always with an English word.

**"What does 'retained' versus 'accessible' mean?"** Retained: how much class information the features contain; measured by what a flexible reader (MLP probe) can find. Accessible: how much of it a simple reader (a linear probe) can read off. In our runs the MLP never finds more than 0.2 points over the linear probe, so a narrow channel does not hide information from a linear reader: it makes the backbone keep less. The k-NN probe is lower than the linear probe at small V (34.8 against 46.5 at V = 4), so a narrow channel under-delivers neighbourhood structure; that was an exploratory observation, not a pre-specified hypothesis.

**"Why does the paper's channel count as 'never narrow'?"** Two reasons. With 2,048 words and 128 candidates (the smallest vocabulary in their appendix is 512) almost every candidate can get its own word, so the game ceiling is about 97%. And with the Gumbel-Softmax relaxation the Receiver is handed a soft vector in training, as far as the paper's description and the code it builds on show, so the message can carry more than one word's worth of information. Our own pilot: 80% training accuracy through a soft message, 30% when the same model is tested with hard symbols.

**"Why a frozen probe and not fine-tuning?"** We want to know what the Sender's backbone retained from the game, not what a second round of training can repair; Mini-Project 3 showed that frozen probes and fine-tuning can rank methods differently.

## Added for the paper-heavy version (2026-11-16, evening)

The slides no longer mention the course or Wang's papers; the two answers above about the course are only for the case that someone asks. The short version: the game is contrastive self-supervised learning with a discrete bottleneck, and we judge it with the standard linear probe.

**"Why 2,048 symbols?"** The authors chose more than twice the 1,000 ImageNet classes, so that the size of the vocabulary does not hint at the number of categories. In their appendix (A.6) they also tried 512, 1,024, 3,072 and 4,096: game accuracy 68.8, 76.3, 81.5 (the 2,048 default), 81.5 and 77.7 on the validation images. They never went below 512.

**"How do they measure that the words mean something?"** Normalised mutual information between the word of a picture and its ImageNet category (mutual information divided by the average entropy, 0 to 1), and a WordNet similarity of the pictures that share a word. The baselines are k-means with 2,048 clusters on SimCLR features (0.59 against the game's 0.58) and the argmax of a SimCLR layer (0.49). The authors say themselves that interpretability is measured with label-based metrics and a few examples, not with human judgements, so I say "partly interpretable".

**"Is the game exactly SimCLR?"** No. It is closely related: the same kind of contrastive loss, the same augmentations and the same temperature (0.1), but the two views go through two different networks and the first view reaches the second through one discrete word. I say "SimCLR with a discrete bottleneck", not "is SimCLR".

**"What exactly is the noise test?"** The trained agents play on 49,152 images of pure noise (384 batches of 128 images at 224 by 224 pixels, pixel values drawn from a standard normal distribution). Chance is 0.8%. Agents trained with augmentation and the SimCLR baseline are at chance. Agents trained without augmentation reach 43.4% (separate Sender and Receiver weights) and 84.7% (shared weights): they communicate with a code about pixels. Without augmentation they also win more often on real images (91 to 93% against 81.5%), which shows that a high game accuracy does not mean a good representation.

**"Why do the agents see different views?"** If both saw the same pixels, a code about pixels would be enough, and earlier work had shown that agents trained on photos can also "communicate" about noise (Bouchacourt and Baroni, 2018). Different random views force the word to describe what stays the same across views: the object.

**"Is a message of one word realistic?"** No, and the authors list it as a limitation: single-symbol messages, with compositionality (longer messages) as the next priority; also random distractors, unlike the co-occurrence of real categories. It is a clean setting in which the channel can be varied, which is why we use it.

**"Why not run it on ImageNet?"** The paper trains two ResNet-50s from scratch for 100 epochs on 16 GPUs with 128 pictures per GPU. We have one GPU, and our question needs many runs: six vocabulary sizes, five seeds each, plus the bit and augmentation controls. So CIFAR-10 with ResNet-18s.

**"Where do the pictures come from?"** The photos on the slides about the paper are ImageNet validation photos (one per class, from the public sample repository EliSchwartz/imagenet-sample-images); the CIFAR pictures are CIFAR-10 test images. The augmented views and the noise image are drawn by me with Pillow, in the style of SimCLR, only for illustration.

**"You say 'as far as we can tell' about the soft message. Why?"** The paper says that the Sender's output goes through a Gumbel-Softmax relaxation with temperature 5 in training and through an argmax at test time. It does not say in so many words what the Receiver is handed in training. The soft vector is our reading of the description and of the default settings of the code it builds on; we have not run their code.

## Added after the last server batches (2026-11-17, the evening before the talk)

The slides are unchanged. These runs finished after the deck was built (one or two seeds each), so they are answers for the questions, not slide content. The numbers are in `../report/REPORT_NOTES.md`.

**"Is the one-word plateau just a matter of training time?"** Partly, and I checked once. The main sweep trains for 100 epochs. With 200 epochs (one seed each) one word gains 2 to 3 points: 69.9 to 73.1% at 2,048 words, 71.0 to 74.0% at 8,192, 70.6 to 72.9% at 65,536. So "near 70%" is a statement about our 100-epoch budget. But the continuous message gains as much (78.5 to 81.0%), so one word stays 7 to 8 points under the continuous message at both lengths. What does change: a 16-bit message gains only 0.2 points and ends 0.4 under the one-word run at 200 epochs (72.5 against 72.9%), where at 100 epochs it was 1.6 above. So at 16 bits the lead of bits over a word is a matter of speed. I have not run 32 bits at 200 epochs, so I cannot say yet whether the 7-point lead of 32 bits over one word also shrinks with training; that is the control I would run next.

**"Did you try CIFAR-100?"** Yes, a first set (two seeds for the vocabulary sizes, one seed for the bit messages). Both patterns come back. The probe rises with the vocabulary: 17.2% at 10 words, 24.3 at 32, 27.1 at 128, 29.3 at 512, 31.8 at 2,048, against 20.5% for an untrained network and 52.3% for a continuous message. At 10 words the backbone is even below the untrained one. Bits beat one word by more than on CIFAR-10: 128 bits reach 51.9% and 32 bits 48.0%, against 31.8% for 2,048 words. Two differences: the curve is still rising at 2,048 words (I had predicted it would flatten), and the share of the untrained-to-continuous gap that 2,048 words close is 35%, against 77% on CIFAR-10.

**"Do the bits win only because the Receiver reads them differently?"** I tested the part of it I could: the Receiver reads the k bits through a learned map to 128 dimensions, as it reads a word. At 5 bits this recovers about 2.5 of the 8.5 points that one word has over bits at the same information (60.1 against 57.6%), at 9 bits 0.5 points, so the low-capacity lead of words belongs mostly to the code. At 16 bits the learned map makes the bits worse by 2.6 points (69.7 against 72.3%, one seed), to the level of one word (70.5%): so at 16 bits the advantage of bits does depend on how they are read. That is why I say "format" and not "discreteness", and I have not tested the map at 32 bits.

**"Maybe one word stalls because the Sender does not use its vocabulary?"** At 65,536 words the Sender uses about 12 bits (3,600 effective words). Raising the balance weight pushes it to use 2 to 3 more bits (up to 14.6 on 50,000 images) and the game accuracy rises to 94 to 96%, but the probe does not: with two seeds per setting the largest change is +0.8 points, and with the strongest weight it falls by 6. So under-use is not the explanation, as far as this intervention can tell.

**"Did you check the seeds?"** The vocabulary sweep has five seeds per point (the spread is 2.7 to 4.2 points at 4 and 10 words, 0.2 to 0.3 from 128 words on). The bit messages, the larger vocabularies and the new controls have one or two seeds, which is why the slide says "pattern, not law".

## Added after the slide review (2026-11-17, night)

The slides changed again: the "agents" sentence, Bouchacourt and Baroni (2018), the "earlier games" column, the ResNet-50 emphasis, the shared/separate distinction and the nMI chart are gone; slide 6 now sets SimCLR and the game side by side; the chart on slide 14 is redrawn on one axis. These are the questions that this invites. (The paragraph "Why do bits go past the one-symbol plateau?" above uses the information the message really carries; the slide now uses the nominal size, and the two views agree.)

**"Why does the paper talk about agents?"** The paper comes from the emergent-communication line of work, where networks play cooperative games and invent a protocol. The authors motivate it by networks that must coordinate on joint tasks (their example is cars warning each other about dangerous objects), so they call the Sender and the Receiver agents. For us they are just two networks: what matters is that the game is a self-supervised objective with a discrete bottleneck, which is why the talk says "two networks" and why slide 2 says the game is self-supervised learning in disguise.

**"Why a temperature of 5?"** The paper gives it as an implementation detail (Gumbel-Softmax temperature 5.0) and, as far as I could read, no reason: no search and no ablation in the main text (I did not check every line of the appendix). In general the temperature divides the scores before the softmax: a low temperature gives samples close to one-hot but noisy gradients, a high one gives smooth samples and smoother gradients but a vector that is far from a word. At 5, over 2,048 scores, the vector is very soft, which is part of why I think the message is almost continuous in training.

**"Did the Sender and the Receiver share their CNN?"** In the paper's main model they do not: two ResNet-50s with separate weights, trained with augmentation. The numbers on my slides (81.5%, 72.0%, 59.0%, the noise test) are for that model, and our own experiments also use two separate networks. The paper has a shared-weights variant as well: with augmentation 82.2% game accuracy (73.7% on the unseen categories), a linear probe of 60.2% on ImageNet (SimCLR 60.6%; 49.1, 31.3 and 78.8 on the three other benchmarks) and 0.8% on noise; without augmentation it reaches 84.7% on noise, against 43.4% with separate weights. (I read these shared-variant numbers from the paper's Tables 1 and 3 through a subagent and did not re-check them against the PDF, so look them up before quoting them.)

**"Is the 78.4% from the paper?"** No. It is our own control on CIFAR-10: the same game and the same two ResNet-18s, but the Sender's vector goes to the Receiver as it is, with no discretisation; linear probe of the Sender's backbone, mean of five seeds. The 43.2% (untrained network) is ours too. The paper has neither number. I call it the SimCLR-like end of the scale because it is the same game with a continuous message; it is not SimCLR itself.

**"On slide 14, which message sizes are compared?"** Both formats are on one axis, the size of the message in bits: a word out of V is log2 V bits (2,048 words are 11 bits), k bits are k bits. Four pairs have the same size: V = 32, 128, 512, 2,048 against k = 5, 7, 9, 11 bits. There the word is ahead: 62.0 against 57.6, 67.1 against 63.5, 69.2 against 67.2, 70.2 against 69.0 (by 4.4, 3.6, 2.0 and 1.2 points). Past 11 bits the word is flat (V = 8,192: 71.2; V = 65,536: 70.5) while bits give 72.3 at 16 bits, which is where the slide stops; 32, 64 and 128 bits (77.3, 78.3, 78.6; continuous message 78.4) are on backup slide 22. The words up to 2,048 are five seeds, the rest two seeds, all 100 epochs. At 65,536 words the Sender really uses only about 12 of the 16 bits.

**"Why not make the word bigger, say V = 2^32?"** The output layer would need four billion scores; V = 65,536 is the largest we trained. That is also why bits are interesting: the size of the message can grow without growing the output layer. So the claim is about what we could reach: from 11 to 16 bits one word does not improve at 100 epochs, and bits go on improving (backup slide 22). What a 2^32-word vocabulary would do, I cannot say.

**"What exactly is shared with SimCLR, and what is not?"** In the paper's setup the Receiver's cosine temperature (0.1) is also the temperature of the contrastive loss of its SimCLR baseline, and the augmentations follow SimCLR's pipeline (crop and resize, colour perturbation, Gaussian blur). The SimCLR baseline was trained for 100 epochs with 128 images per GPU and no negatives shared across GPUs. What differs: the message between the two views is one word, and the two sides are two different networks (SimCLR uses one encoder for both views). The part of the paper that I could read does not state the baseline's backbone or training images explicitly, so I do not say "same network" or "same images".

**"The last slide says 'Next: other datasets, longer training'. Have you started?"** Yes, and the first results exist: CIFAR-100 (a first set) and 200-epoch runs (one seed each) finished the night before the talk. They are in the two entries above ('Did you try CIFAR-100?' and 'Is the one-word plateau just a matter of training time?'); they are not on the main slides.

## Added after the second slide review (2026-11-17, late night)

The slides changed once more. The chart on slide 14 stops at 16 bits (32 to 128 bits are on a new backup slide, 22). The final report and its date, "ResNet", "temperature 0.1", "shared encoder", "80 categories" and the count of words used on the unseen categories are gone from the slides and the script. The script is now in simple English, and `reading_script.txt` is the same text as plain text. These are the questions this invites.

**"What are the 80 categories?"** The paper's out-of-distribution test set. The authors "randomly picked (and manually sanity-checked) 80 categories" from the whole ImageNet database, chosen to be neither in ILSVRC-2012 nor hypernyms or hyponyms of its categories (their examples: eucalyptus, yellowtail, drawer; they say the categories are on purpose "not tremendously different" from the ILSVRC ones: plants, fish, furniture), and they sampled 128 images per category (10,240 images; the paper does not state the total). The purpose is to check that the symbols do not overfit the specific training classes but are general enough for somewhat related categories. Game accuracy there is 72.0% for the main model (ILSVRC validation: 81.5%), and the paper's Table 2 says 1,752 distinct symbols are used there (2,042 on the validation images). I checked this against the HTML version of the paper (sections 3.2, 4.1 and 4.2, Tables 1 and 2) through a subagent; I did not check the appendix. The slide says only "new categories: kinds of pictures that were never in the training set".

**"What were the three explanations you tested?"** They are three explanations of Finding 1: why the probe keeps rising from 10 to 2,048 words although ten words could name the ten CIFAR classes. Each was tested by changing one thing, and each was rejected (backup slide 19). *Class capacity*: a word can say at most which of the 10 classes a picture belongs to, so words beyond 10 should not help; but the probe gains 15.2 points from V = 10 to V = 2,048, in all five seeds. *Game difficulty*: with few words many candidates share a word, so the game is hard, and the backbone might simply follow how well the game can be played (the collision ceiling depends on V/N); but changing N at fixed V barely moves the backbone: the average error is 0.8 points when predicting from V and 2.8 when predicting from V/N. *Gradient directions*: a V-way head sends at most V - 1 directions back into the Sender; but a continuous message of V - 1 numbers has the same limit and gives 71.1% at V = 4, against 48.4% for four words (same two seeds).

**"Why does the figure stop at 16 bits? What happens with more bits?"** 16 bits (65,536 words) is the largest size at which both formats exist: V = 65,536 is the largest vocabulary we trained. With more bits the bit message keeps rising: 77.3% at 32 bits, 78.3% at 64, 78.6% at 128 (two seeds each, 100 epochs), against 78.4% for the continuous message. That is backup slide 22. I do not claim more than the 16-bit comparison on the main slides because of the next two answers.

**"Is the lead of the bits at 16 bits real?"** At 100 epochs, yes: both seeds of the 16-bit message (72.23, 72.30) are above both seeds of the 65,536-word message (70.62, 70.47), a gap of 1.7 points against a seed spread of about 0.1. Three things limit it. (1) With 200 epochs (one run each) the word catches up: 72.85% (65,536 words) against 72.45% (16 bits), so at least part of the lead is training speed; 32 bits was not run at 200 epochs. (2) If the Receiver reads the 16 bits through a learned map, as it reads a word, the message gets 69.7% (one seed), the level of one word, so the lead depends on how the bits are read. (3) "The same size" means the same nominal size: the 16-bit message really uses about 16 bits (15.97 measured in one seed), while the 65,536-word message uses about 12. Forcing the word to use more (balance weights 0.03, 0.1, 0.3; up to about 14.6 bits) did not raise the probe (70.0, 69.1, 64.3 against 70.5 with the default weight). So I say "a pattern at 100 epochs, for a Receiver that reads the bits directly", and "we do not know why yet".

**"Why did you take the temperature and the shared encoder off the SimCLR slide?"** They are details that the audience does not need to follow the comparison. The facts, if asked: the paper's Receiver uses a cosine temperature of 0.1, which is also the temperature of its SimCLR baseline; SimCLR uses one encoder for both views, while the game has two networks (the main model of the paper does not share weights). The slide now says what is the same (two random views, a contrastive loss that finds the match, a linear probe at the end) and what changes (one word between the two views).

**"Do you have other datasets or longer runs?"** See the two answers in the section "Added after the last server batches": CIFAR-100 (first set) and 200 epochs (one seed each). They are not on the main slides.

## Added after the third slide review (2026-11-18, after midnight)

**"Is it the discreteness or the vocabulary that hurts the Sender?"** What we measured: (1) with a hard one-word channel, the linear probe goes from 46.5% (4 words) to 70.2% (2,048 words); (2) the continuous message, the same game without the one-word bottleneck, gets 78.4%, so at 2,048 words the discrete channel is 8.2 points below it. We did not train a relaxed (Gumbel-Softmax) Sender at every vocabulary size for a probe comparison; the relaxed recipe was tried once at V = 2048 and only its game accuracy was looked at (80% in training through the soft message, 30% with hard symbols). So the claim on the take-aways slide is: the narrower the vocabulary, the worse the backbone, and a discrete channel stays below the continuous message. It is not a claim about relaxed against hard training at the same V.

**"Why are the page numbers 17 to 24 on the backup slides?"** The count continues, so a slide number in a question matches the screen: slide 22 is "More bits: up to 128".

**"What does the last slide say about AI?"** "AI assistance was used for figures and language polishing." The report's acknowledgment is the complete one: it names the tool and says what it was used for (code, experiment scripts, data analysis, drafts of text and of the talk script), as the course AI policy asks.
