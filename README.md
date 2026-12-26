# tensortop

Watch a language model work. tensortop shows which parts of the model file
llama.cpp uses for every piece of text it writes, live, and whether those parts
are in memory or have to come from the disk.

**Status: planned.** There is nothing to run yet. This page says what the tool
is meant to do, how, and what it cannot do.

## What it shows

A language model is a file full of numbers, grouped into named blocks called
tensors. To write the next piece of a text, called a token, the engine runs
through the model once. Which tensors does it use on the way? Are their bytes in
memory, or do they have to come from the disk first? How much of the model is
used over a hundred such passes?

tensortop attaches to an engine that is already running and draws the answer
in the terminal. The model is a map with one row per layer. The map shows:

- which tensors the engine used in this pass, and, in models that have them,
  which experts (explained below);
- which of their bytes are in memory;
- which bytes were read from the disk during this pass. That can be far more
  than the pass used, because the kernel reads ahead;
- how much of the model the last passes used in total (*used* in the picture),
  and how much memory the kernel has to keep for that (*held*). The kernel keeps
  memory in pieces. With small ones, as in the picture, that is about one
  percent more. With pieces of 2 MiB it can be more than twice as much.

To attach, tensortop needs no patch, no special build and no restart of the
engine. Some of the views need an engine that was started with an option; the
table further down says which. The map is drawn about five times a second. Pause
it to go through the passes one by one.

This is the picture it is meant to draw. The model has 16 layers with 64
experts each. The engine was started with `--no-repack` and has less memory
than it wants.

```
 tensortop   llama-server 4711   OLMoE-1B-7B Q4_K_M   3.92 GiB            LIVE
 pass 122    0.40 s   2.5 tokens/s  used 0.69 GiB 18 %    in RAM 2.10 GiB 54 %
 from disk   100 MiB, 90 MiB of it used    ▂▁▃▂▆▄▅▁▂▁▄▂▂▃▆█▃▄▂▂▂▅▆▄▂▅▂▄▂▂▄▅█▄▄▂
 last 64 passes   used 3.16 GiB 81 %  held 3.19 GiB 81 %    K/V cache 0.12 GiB
     n qkvo 0               16              32              48            63
   0 █ ████ --▒█· ▒▒ -▒-·  ▒  -▒▒▒·-·▒-▒-●▒●█·-▒▒  █▒·  -█·-·  -●▒ -●-····-▒
   1 █ ████ █ █▒ -█▒-·█   ·    ·   -▒-●-█-···▒··-·▒▒   █-·▒     -·-▒█   ·▒▒▒
   2 █ ████ ▒● -●- ▒-   ▒▒▒·-  -█·▒█·-·-▒-   ▒·    ▒-▒▒█-█ -▒█ -●▒  ·▒·    ▒
   3 █ ████ -··█-█▒--▒--▒-   -·▒··--▒-   -▒·█·█--▒-  -█--▒··- -▒- ▒-█-··-█●·
   4 █ ████ -▒    ·-·- ▒     -█- ▒█▒ -▒- -●- -·-·-███-▒▒-·     -· █  ·-▒  ·█
   :
 end █ █    token table    -      ●          -      -       -      -
 █ used  ● used, from disk  ▒ used lately  · in RAM  - partly  blank: not in RAM
 ↑↓ layer  enter open  space pause  ←→ pass  w window  s sources  ? help  q quit
```

`n` stands for the small tensors of a layer, `q k v o` for its attention
matrices, `0` to `63` for its experts. `end` is the output matrix, and beside it
the table with one row per token. The bars show how much came from the disk in
each of the last passes. The K/V cache is what the engine remembers of the text
so far.

It is a drawing, not a run of tensortop. Which experts were used comes from a
run of the real model that [moepager](https://github.com/shreshth006/moepager)
published, and where their bytes lie comes from the model's file. What was in
memory is simulated. The time per pass is moepager's measurement with 2.5 GB of
memory and with the kernel's read-ahead switched off. With that laptop's own
setting, which reads 32 times as much ahead as the kernel's default, a pass took
more than a second and read more than a gigabyte.

## When it is interesting

In an ordinary model every layer works on every token, so for each new token
the whole map lights up. That is the truth, but there is little to see in it.

Mixture-of-experts models are different, for example gpt-oss, Qwen3-30B-A3B or
OLMoE. Each layer holds many alternative blocks, the experts, and picks a few of
them for each token. The model in the picture uses 8 of its 64 experts per
layer. Together with the parts that every pass reads, one pass uses about 18
percent of the file. Such a model can run in less memory than its size, if the
right parts are there at the right time. tensortop shows which parts those are,
and what it costs when they are missing.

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
the model file. If the two do not agree, it says so and shows less. One key
shows where each kind of value comes from. What tensortop cannot find out is
shown as unknown. It is never guessed.

## What you will see in each case

| How the engine runs | Tensors used | Experts used | In memory | From the disk |
|---|---|---|---|---|
| llama.cpp on the processor with `--no-repack` | yes | yes | yes | yes, whenever it happens |
| llama.cpp on the processor, default options, x86 | yes | yes | yes; about three quarters of a 4-bit model is a copy | yes, for the rest |
| Ollama (0.30 or newer) without a graphics card | yes | yes | yes; nearly all of it is a copy | only while loading |
| llama.cpp or Ollama, the whole model on a graphics card | as the engine lists them | no | only that they are on the card | only while loading |
| llama.cpp, an expert model too large for the card. By itself it leaves the experts of some layers on the processor | yes | in those layers, while an answer is written | for those experts | for those experts |
| llama.cpp with `--cpu-moe`: all experts on the processor, the rest on a card | yes | while an answer is written | for the experts | for the experts, with `--load-mode mmap` |
| Any other program that has a model file open | no | no | yes | yes |

The rows about graphics cards have not been tried. They rest on the source code
of llama.cpp and of AMD's driver. Other drivers were not looked at.

## What it cannot show

- **Engines that do not compute with llama.cpp's library.** Passes and
  tensors can be seen in programs that use its library, ggml. llama.cpp's own
  tools come first, then Ollama.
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
into the kernel. It needs Linux on an x86-64 processor, and will be tested from
Linux 6.12 on.

It never changes the engine's data and never stops the engine. While
tensortop is attached, the kernel keeps breakpoints in a few pages of the
engine's code. They are gone when tensortop ends. One small page that the kernel
adds for them stays until the engine ends. The aim is that the engine loses less
than one percent of its speed. This has not been measured yet.

A recording holds no text unless you ask for it. Treat it as private all the
same: from the experts that were used, somebody can work out a part of what was
written.

## Planned commands

    tensortop model FILE                    # the map of a model file, and how
                                            # much of it one token uses
    sudo tensortop                          # list the engines that run
    sudo tensortop attach llama-server      # follow a running engine
    sudo tensortop run -- llama-server ...  # start an engine and follow it
    sudo tensortop record -o FILE llama-server   # record without a screen
    tensortop replay FILE                   # play a recording
    tensortop report FILE                   # tables from a recording

`attach` and `run` record as well, with `--record FILE`. `model`, `replay` and
`report` need neither root nor an engine.

## Stages

1. **Observe.** The live map, and a recording of a real model lighting up
   pass by pass.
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
