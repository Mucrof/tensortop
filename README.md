# tensortop

Watch a language model work. tensortop shows which parts of the model file
llama.cpp uses for every piece of text it writes, live, and whether those parts
are in memory or have to come from the disk.

**Status: early.** It works with llama.cpp on the processor of an x86-64 machine
with Linux, and there is no release yet. With a graphics card, and with Ollama,
it has not been tried.

## What it shows

A language model is a file full of numbers, grouped into named blocks called
tensors. To write the next piece of a text, called a token, the engine runs
through the model once. Which tensors does it use on the way? Are their bytes in
memory, or do they have to come from the disk first? How much of the model is
used over a hundred such passes?

tensortop attaches to an engine that is already running and draws the answer in
the terminal, in colour. It can also record the engine and show any pass of it
later. This is pass 40 of a recording, printed without the colours. The engine
had 2.5 GiB of memory for a model of 3.9:

```
 tensortop   llama-server 1244261   Olmoe Instruct Hf Q4_K_M   3.92 GiB  REPLAY
 pass 40     0.29 s   3.4 tokens/s   used 0.69 GiB 18 %    in RAM 2.32 GiB 59 %
 from disk   79 MiB, 65 MiB of it used   █▇▇▄▆▄▃▅▇▅▄▃▅▃▂▃▂▂▂▃▄▂▄▂▄█▄▄▄▃▄▄▃▃▃▃▃▃
 last 39 passes   used 3.24 GiB 83 %  need 3.26 GiB 83 %      K/V cache 128 MiB
     n qkvo 0       8       16      24      32      40      48      56    63
   0 █ ████ -▒-  ▒█●-▒--▒▒-·- -█-▒●--▒-▒▒-●--- -█▒▒ -▒-·●-▒-▒-▒- - ·▒▒--●▒·-
   1 █ ████ -·-▒▒▒·-●▒ -▒-- -▒-▒·-▒█- -█- --▒█-▒▒▒-▒--▒- ·●-▒--▒█▒·●- --·-█·
   2 █ ████ -▒·█-  ▒- -█-●▒▒█  ▒-▒█·-·▒▒-▒··-▒▒●▒▒--▒-●-▒▒- ·-▒-   ---▒▒▒- █
   3 █ ████ --▒- -·-▒--·█   --·-▒▒- ▒ -·-●█ ▒-▒- █▒-▒-█  █-▒▒▒▒-▒-█-·▒▒▒-· ●
   4 █ ████ ▒█- -█--▒▒-- ·▒--- -▒-▒●▒-▒ -    --·-▒▒  ·█●-- - -··▒●--█-·█- ▒-
   5 █ ████ -▒-▒▒--·-█▒▒ █▒   ▒▒·-█▒- -▒- █---█---      █- ▒ ▒--●-▒--▒●-  -·
   6 █ ████ ▒ ▒-█--   --▒▒-█▒ ▒ ---●██▒ ▒-·--█ --  --   -- ·▒-▒- - █▒- -▒-█·
   7 █ ████ -▒-  ▒  -▒-   -▒█--·--▒█  ▒--██-▒---·▒▒- █-█--▒-█-·-·▒--█▒-▒·▒ -
   8 █ ████ ▒█▒-▒- ·-●●--▒-▒ ▒█ -█-▒▒▒---·█·-▒▒█▒---▒▒--    -▒█- ▒ ▒·▒     ▒
   9 █ ████ ▒▒▒  -  --  -█▒-█-█--█·● -▒▒--▒--- ▒▒▒▒●--··▒█- ----●··▒▒-▒· ·▒▒
  10 █ ████ ▒- - --█·▒--█-·▒-▒  -·--▒▒·-▒▒··▒·-██▒█▒-·--   ▒--█-▒▒█  -●-▒-·▒
  11 █ ████ █ -▒--█●- -▒  -▒▒·▒·-·●-●-▒-▒-●-·-▒---●-  ---·  -▒▒--▒▒---▒▒-█-
  12 █ ████ █----- ▒-●▒- -▒█·-█· ▒- -█▒·-- -●▒▒-·-  █-▒---·-▒-▒-▒▒-   --·-●-
  13 █ ████ -·-▒-- -▒-- --█-  -  -▒-·-·----▒---█▒-▒▒█▒ -●---██▒-- ---▒-●-·-█
  14 █ ████ ---█-● -█--- --▒·▒--··-▒--  -·-- -▒▒-·█ -█-█▒●▒-▒·-·-· -·▒-█-- ▒
  15 █ ████   ▒- ▒- -▒-- -█·-  -▒█-▒- █--   █▒-·--▒●▒-   ▒-█-█- --·█· - -··▒
 end █ █    token table  1 row looked up, 2 % in RAM

 text  way, the food, the weather, the people, and what each country is known
       for. Do not use lists.¶
       <|assistant|>¶
       A journey from Lisbon to Tallinn on foot is an adventure that takes you
       through some of the most beautiful and historic regions of Europe. The
       route covers several countries, each with its unique culture,

 █ used in this pass                       · not used lately, in RAM
 ● used, at least partly from the disk     - not used lately, partly in RAM
 ▒ used one to three passes ago              blank: not used lately, not in RAM
```

The model is a map with one row per layer. `n` stands for the small tensors of a
layer, `q k v o` for its attention matrices, and `0` to `63` for its experts,
which are explained below. `end` is the output matrix. The lines above the map
say:

- **used**: how much of the model this pass has used, and the last passes
  together. This model uses a sixth of itself for a token, and most of itself
  within forty.
- **in RAM**: how much of the model is in memory.
- **from disk**: how much was read for this pass, and how much of it the pass
  has used. The rest was read because the kernel reads ahead. Each bar is what
  one pass has read, and the last one is this pass.
- **need**: how much memory it takes to keep all that the last passes have used.
  It is a little more than they used, because the kernel keeps a file in pieces.
  This engine needs 3.26 GiB and has 2.5, so parts of the model leave the memory
  and have to be read again.
- **K/V cache**: what the engine remembers of the text so far.

Below the map stands the text that the model has read up to this pass: the end
of the question, and then its own answer. The last word, here a comma, went into
this pass. tensortop shows the text only when you start it with `--text`.

You can pause, go back through the passes one by one, open a layer to see its
tensors, and open a tensor to see which of its pages are in memory. Press `?`
for the keys, and `s` to see where each kind of value comes from.

tensortop needs no patch, no special build and no restart of the engine. Some of
the views need an engine that was started with an option; the table further down
says which.

## When it is interesting

In an ordinary model every layer works on every token, so for each new token
the whole map lights up. That is the truth, but there is little to see in it.

Mixture-of-experts models are different, for example gpt-oss, Qwen3-30B-A3B or
OLMoE. Each layer holds many alternative blocks, the experts, and picks a few of
them for each token. The model in the picture uses 8 of its 64 experts per
layer. Such a model can run in less memory than its size, if the right parts are
there at the right time. tensortop shows which parts those are, and what it
costs when they are missing.

## Try it

To build it you need Rust 1.89 or newer, clang, make, pkg-config, a C compiler,
and the headers of zlib and libelf. On Ubuntu and Debian the packages are
`clang`, `build-essential`, `pkgconf`, `zlib1g-dev` and `libelf-dev`.

    cargo build --release
    cd target/release
    ./tensortop model FILE.gguf   # the map of a model file, and how much of it
                                  # one token uses. Needs no engine and no root
    sudo ./tensortop doctor       # what this machine lets tensortop see

Then start an engine, follow it from a second terminal, and ask it something:

    llama-server -m FILE.gguf --no-repack
    sudo ./tensortop attach       # with --text it also shows the words

| Command | What it does |
|---|---|
| `tensortop` | Lists the engines that run |
| `tensortop model FILE` | Draws the map of a model file |
| `tensortop attach [ENGINE]` | Follows a running engine. `ENGINE` is a process number or a name, and can be left out when only one runs |
| `tensortop show [ENGINE]` | Prints one line per tensor: its size, how much of it is in memory, and whether the engine reads it from the file or from a copy |
| `tensortop record -o FILE [ENGINE]` | Records without a screen. `attach` records too, with `--record FILE` |
| `tensortop replay FILE` | Plays a recording. With `--pass N --print` it prints one pass, as above |
| `tensortop doctor` | Says what works on this machine, and what is missing |

`attach`, `show` and `record` need root. `model` and `replay` need neither root
nor an engine. A recording holds no text of the conversation, unless you ask for
it with `--text`. Treat it as private all the same: from the experts that were
used, somebody can work out a part of what was written.

## How it works

tensortop puts two answers together. The engine knows what it uses, and the
kernel knows where the bytes are. The name of a tensor connects the two.

**The engine.** llama.cpp keeps a list of work. The list names every tensor that
a pass will read, and while the pass runs, the engine writes down which experts
it has picked. Small programs in the kernel (eBPF) notice when the engine calls
the functions that handle this list, and tensortop reads it from outside.

**The kernel.** It knows which parts of the model file are in memory. It reports
every part that is read into its file cache or dropped from it.

Before it draws anything, tensortop compares what it read from the engine with
the model file. If the two do not agree, it says so and shows less. What
tensortop cannot find out is shown as unknown. It is never guessed.

## What you will see in each case

| How the engine runs | Tensors used | Experts used | In memory | From the disk |
|---|---|---|---|---|
| llama.cpp on the processor with `--no-repack` | yes | yes | yes | yes, whenever it happens |
| llama.cpp on the processor, default options, x86 | yes | yes | yes; about three quarters of a 4-bit model is a copy | yes, for the rest |
| Ollama (0.30 or newer) without a graphics card | yes | yes | yes; nearly all of it is a copy | only while loading |
| llama.cpp or Ollama, the whole model on a graphics card | as the engine lists them | no | only that they are on the card | only while loading |
| llama.cpp, an expert model too large for the card. By itself it leaves the experts of some layers on the processor | yes | in those layers, while an answer is written | for those experts | for those experts |
| llama.cpp with `--cpu-moe`: all experts on the processor, the rest on a card | yes | while an answer is written | for the experts | for the experts, with `--load-mode mmap` |

The first two rows have been tried, with four builds of llama.cpp: one from
source, one that is linked statically, the official release, and the package of
Ubuntu. The other rows rest on the source code of llama.cpp, of Ollama and of
AMD's driver. Other drivers were not looked at.

## What it cannot show

- **Engines that do not compute with llama.cpp's library**, ggml. tensortop
  refuses to follow them.
- **What a graphics processor reads.** AMD's driver has no interface that shows
  this to a monitor. When the GPU computes the experts, tensortop cannot see
  which ones ran. llama.cpp has an option that computes them on the processor
  and the rest on the GPU (`--cpu-moe`). With it they should be visible while an
  answer is written. A prompt of 32 tokens or more still goes to the GPU, unless
  `--no-op-offload` is given as well.
- **Disk reads with default options on x86.** Without a GPU, llama.cpp
  rearranges most 4-bit weights while loading, and computes with that copy.
  tensortop shows which parts of the copy are used. But the copy lies in
  ordinary memory and is not read from the model file again. To watch bytes come
  and go, start the engine with `--no-repack`. With less memory than the copy
  takes, an engine with default options does not run at all, unless the system
  can swap.
- **Reads that go past the kernel's file cache.** llama.cpp's own expert cache
  (`--moe-cache-mib`, for machines with a GPU) reads this way when memory is
  short. So does direct loading, which Ollama uses with AMD's ROCm when the
  graphics processor is part of the main processor.
- **Single answers when several are computed together.** A server can work on
  several requests in one pass. The map is right for the pass, not for each
  answer.

## What it needs, and what it does to the engine

It needs root, because it reads another process's memory and loads programs
into the kernel. It needs Linux on an x86-64 processor, and has been tested on
Linux 6.12, 7.0 and 7.4.

It never changes the engine's data and never stops the engine. While
tensortop is attached, the kernel keeps breakpoints in a few pages of the
engine's code. They are gone when tensortop ends. One small page that the kernel
adds for them stays until the engine ends.

It costs the engine a little time in every pass. In a virtual machine with seven
processors, a pass of the model in the picture takes 53 milliseconds when all of
it is in memory. Following it made no difference that could be seen, and most
likely less than 0.7 percent. What tensortop does in a pass takes as long on a
faster machine, so there the percentage is higher. In a model with 48 layers of
experts it was 0.46 milliseconds per pass, and most of that is for seeing which
experts are used. The option `--no-experts` leaves them out, and 0.1
milliseconds remain.

## What comes next

1. **Observe.** Starting an engine and watching it load. A real graphics card,
   and Ollama.
2. **Measure.** From recordings: how much of a model is used over time. From
   series of test runs: how fast it runs with less memory than it wants.
3. **Act.** Take the data to the developers of the engines.

## Related work

Parts of this exist, and they are worth knowing.

- [ProfInfer](https://arxiv.org/abs/2601.20755) is the closest. It also
  attaches to an unmodified llama.cpp with eBPF. It records operations by name,
  the numbers of the experts, and how often memory had to be fetched from the
  disk. It is a profiler: the data is looked at after the run, and it does not
  say which tensors are in memory.
- [colibri](https://github.com/JustVugg/colibri) is an engine that draws a
  live map of its own experts, by use and by place. It shows only itself, and
  only the experts.
- [Nabu](https://github.com/Steallarblade/Nabu) is a desktop program that shows
  the matrices and experts of a layer while they compute. It needs its own
  patched llama.cpp, and does not show where the bytes are.
- [moepager](https://github.com/shreshth006/moepager) watches which experts
  of a model file are read from the disk, and reads the rest of an expert as
  soon as a part of it was asked for.
- [mlxtop](https://github.com/maximpri/mlxtop) is a live terminal view of
  running engines. It shows memory, paging and tokens per second. On macOS it
  also says when a model is read from the disk; on Linux it estimates that from
  a counter of the whole machine. It does not look at tensors.
- [llm-visuals](https://github.com/DingoOz/llm-visuals) is a live terminal
  view of inference servers. It shows real expert numbers only with a patched
  server. It also shows what the whole server reads from the disk, but not which
  tensor that belongs to.
- [SparSEEty](https://arxiv.org/abs/2608.02995) and
  [MoEcho](https://arxiv.org/abs/2508.15036) are security papers. They watch
  from outside which weights or which experts are used, and recover text from
  that.
- llama.cpp has [its own cache for experts](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
  on machines with a GPU, and can write down which experts were used while that
  cache is on.
- [vmtouch](https://github.com/hoytech/vmtouch),
  [wss](https://github.com/brendangregg/wss) and
  [damo](https://github.com/damonitor/damo) show which parts, or how much, of a
  file or a process is in memory or in use, without knowing what the bytes mean.

As far as a search could tell, no published tool does all of this at once:
live, from outside, for every tensor of a running engine, and with the place
of its bytes.
