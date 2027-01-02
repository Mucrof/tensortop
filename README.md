# tensortop

tensortop shows which parts of a model llama.cpp uses for each token, live in
the terminal, and whether they are in RAM or have to be read from disk. It
attaches to a running, unmodified engine.

**Status: early development.** It works with llama.cpp, Ollama, ik_llama.cpp and
other programs that contain llama.cpp, such as KoboldCpp and llama-cpp-python,
running on the CPU of an x86-64 Linux machine. There is no release yet, and GPU
offloading has only been tested with a software driver, not with a real GPU.

## What it shows

A model file is a collection of named tensors. To generate a token, the engine
runs one forward pass through the model. For each pass, tensortop shows:

- which tensors and experts were used,
- whether they were in RAM or had to be read from disk first,
- how much RAM it would take to avoid these disk reads.

It can also record an engine, replay the recording later, and calculate from it
how much RAM the model needs. This is pass 40 of a recording, printed without
colors. The engine was limited to 2.5 GiB of RAM and ran a 3.9 GiB model:

```
 tensortop   llama-server 1244261   Olmoe Instruct Hf Q4_K_M   3.92 GiB  REPLAY
 pass 40     0.29 s   3.4 tokens/s   used 0.69 GiB 18 %    in RAM 2.32 GiB 59 %
 from disk   79 MiB, 65 MiB of it used   █▇▇▄▆▄▃▅▇▅▄▃▅▃▂▃▂▂▂▃▄▂▄▂▄█▄▄▄▃▄▄▃▃▃▃▃▃
 last 39 passes   used 3.24 GiB 83 %  need 3.26 GiB 83 %       KV cache 128 MiB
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
 end █ █    token_embd   1 row used, 2 % in RAM

 text  way, the food, the weather, the people, and what each country is known
       for. Do not use lists.¶
       <|assistant|>¶
       A journey from Lisbon to Tallinn on foot is an adventure that takes you
       through some of the most beautiful and historic regions of Europe. The
       route covers several countries, each with its unique culture,

 █ used in this pass                     · not used recently, in RAM
 ● used, at least partly read from disk  - not used recently, partly in RAM
 ▒ used 1 to 3 passes ago                  blank: not used recently, not in RAM
```

Each row is a layer. `n` stands for its small tensors such as the norms, `qkvo`
for its attention matrices, and `0` to `63` for its experts, which are explained
below. The last row, `end`, contains the tensors outside the layers: the output
norm, the output matrix and the token embeddings (`token_embd`). The lines above
the map show:

- **used**: how much of the model this pass has used, and how much the last
  passes have used together. This model uses 18 % of its weights for one token,
  and 83 % within 39 tokens.
- **in RAM**: how much of the model is in RAM at the end of the pass.
- **from disk**: how much was read from disk during this pass, and how much of
  that was actually used. The rest is the kernel's read-ahead. Each bar is one
  pass, with the current one on the right.
- **need**: how much RAM the page cache needs to hold everything that the last
  passes have used. This is slightly more than **used**, because the kernel
  caches files in larger chunks. This engine needs 3.26 GiB but only has 2.5, so
  the kernel keeps evicting parts of the model and reading them again.
- **KV cache**: the size of the KV cache.

Below the map is the text that the model has processed so far, in this case the
end of the prompt and the beginning of the answer. The last token, a comma, is
the input of this pass. tensortop only captures text if you start it with
`--text`.

You can pause, step back through earlier passes, open a layer to list its
tensors, and open a tensor to see which of its pages are in RAM. Press `?` for
help and `s` to see where the data comes from.

With speculative decoding, the engine first proposes several tokens and then
checks them in a single pass. If a prediction head of the model itself proposes
them (MTP), the passes of that head count as a part of the pass that checks its
tokens. A separate draft model has its own map, and `m` switches between the
two. This also works with EAGLE3 and DFlash models.

If a request contains an image or audio, llama.cpp first encodes it with a
separate model (`--mmproj`). This encoder also has its own map and its own
passes. If one of them takes several seconds, the title says ENCODING. The passes
in which the text model then reads the result count as a part of the prompt.
Models that generate speech work the same way: the passes of everything in the
`--mmproj` file belong to that file, also if llama.cpp loads a part of it as a
second text model.

The engine needs no patch, no special build and no restart. Some views only work
if the engine was started with certain options. See [Supported
configurations](#supported-configurations).

## Dense and MoE models

A dense model uses all of its layers for every token, so the whole map lights up
in every pass. There isn't much to see.

Mixture-of-experts (MoE) models such as gpt-oss, Qwen3-30B-A3B or OLMoE are more
interesting. Each layer has many experts and selects a few of them for each
token. The model above uses 8 of its 64 experts per layer. Such a model can run
with less RAM than its size if the right experts are cached at the right time.
tensortop shows which ones these are, and what it costs when they are missing.

Granite Switch is a dense model that contains several LoRA adapters and uses at
most one of them for each token. tensortop shows the used adapters in the same
way as experts. In the passes of a long prompt before the last one they are
unknown, and also if a GPU computes the last layer. llama.cpp replaces the
control token that selects an adapter with a normal token, and `--text` shows
that one, for example `<` instead of `<|guardian-core|>`.

## How much RAM a model needs

`tensortop report` prints how much of the model a recorded engine used, and how
much it would read from disk with less RAM. These are two of its tables for the
recording above, in which each pass generates one token:

```
            used, GiB              RAM needed, GiB, with folios of
                                   256 KiB           2 MiB
  passes   median              max   median      max   median      max
       1     0.69    18 %     0.69     0.78     0.78     1.34     1.39
       2     1.03    26 %     1.10     1.16     1.25     1.99     2.16
       4     1.47    38 %     1.65     1.65     1.84     2.65     2.89
       8     2.06    53 %     2.29     2.25     2.47     3.27     3.44
      16     2.61    67 %     2.90     2.78     3.05     3.62     3.70
      32     3.03    77 %     3.29     3.16     3.40     3.77     3.82
      63     3.56    91 %     3.56     3.62     3.62     3.86     3.86

               read per pass with folios of
  page cache       4 KiB     256 KiB       2 MiB
    1.00 GiB     301 MiB     363 MiB    1.34 GiB
    1.50 GiB     191 MiB     235 MiB     617 MiB
    2.00 GiB     117 MiB     152 MiB     522 MiB
    2.50 GiB      65 MiB      83 MiB     297 MiB
    3.00 GiB      28 MiB      33 MiB     166 MiB
    3.50 GiB           ?           ?      47 MiB
    4.00 GiB           0           0           0
```

One token uses 18 % of the model, and 63 consecutive tokens together use 91 %.
The kernel caches files in chunks called folios, whose size depends on the file
system and the disk's read-ahead. With the default read-ahead, a folio has at
most 256 KiB. Larger folios also contain experts that aren't used, so the page
cache needs more RAM.

The second table is a prediction for a page cache that can only hold this much
of the model and evicts the least recently used data first. A `?` means that the
recording is too short to tell. The kernel does worse than the prediction. This
engine had 2.3 GiB of the model in RAM. For each token, it read 105 MiB of the
data that it used, instead of the predicted 86 MiB, and the kernel's read-ahead
added another 20 MiB.

A third table shows which tensors had to be read again:

```
                      used by a pass   read from disk   of it used
  embedding table            1.1 KiB          154 KiB        768 B
  attention                  152 MiB          1.7 MiB      1.7 MiB
  experts                    465 MiB          122 MiB      103 MiB
  output                      81 MiB          800 KiB      800 KiB
  other                      8.5 MiB          116 KiB      116 KiB
```

Every token uses all attention matrices and the output matrix, and the kernel
kept nearly all of them in RAM. It evicted experts instead: 22 % of the expert
data that a token used had to be read from disk.

If a part of the model is on a GPU, all of these numbers are only about the
rest. For Granite 3.1 1B (782 MiB) with `--cpu-moe`, the report says that one
token uses 174 MiB of the 737 MiB that aren't only on the GPU. Experts on the
GPU don't matter for these tables, so it's no problem that tensortop can't tell
which ones were used.

How fast the engine still is has to be measured. `bench/ram_limit.py` lets
llama.cpp generate the same text under different memory limits. These are the
medians of five or six runs per limit on the development machine, a VM with 4
threads for the engine, `--no-repack` and the default read-ahead:

| RAM limit, relative to the size of the model | OLMoE 1B-7B, 3.92 GiB | Read from disk per token | Granite 3.1 1B, 0.77 GiB | Read from disk per token |
|---|---|---|---|---|
| no limit | 23.6 tokens/s | 0 | 46.8 tokens/s | 0 |
| 100 % | 18.6 tokens/s | 1.9 MiB | 23.5 tokens/s | 7.9 MiB |
| 90 % | 11.7 tokens/s | 15.7 MiB | 15.4 tokens/s | 25.0 MiB |
| 80 % | 6.5 tokens/s | 43.5 MiB | 9.8 tokens/s | 57.3 MiB |
| 70 % | 4.9 tokens/s | 83.1 MiB | 6.8 tokens/s | 113 MiB |
| 60 % | 3.2 tokens/s | 135 MiB | 2.8 tokens/s | 332 MiB |
| 50 % | 2.6 tokens/s | 203 MiB | 2.7 tokens/s | 337 MiB |

The limit includes the engine's other memory, 162 MiB with OLMoE and 81 MiB with
Granite. Down to 70 %, almost only experts are read again. With Granite and less
RAM than that, the kernel also evicts the matrices that every token needs. The
speed depends on the disk, so expect other numbers on another machine. All runs
are in `bench/results`, and `bench/ram_limit.py table DIR` prints them with the
range of each value.

## Getting started

You need Rust 1.89 or newer, for example from [rustup](https://rustup.rs), and
clang, make, pkg-config, a C compiler and the headers of zlib and libelf:

    # Ubuntu, Debian
    sudo apt install clang build-essential pkgconf zlib1g-dev libelf-dev
    # Fedora
    sudo dnf install clang make gcc pkgconf-pkg-config zlib-devel \
        elfutils-libelf-devel
    # Arch
    sudo pacman -S --needed clang make gcc pkgconf zlib libelf

The build is tested on Ubuntu 24.04 and 26.04, Debian 13, Fedora 43 and Arch,
and with clang 17 to 23. To build tensortop and look at a model file:

    cargo build --release
    cd target/release
    ./tensortop model FILE.gguf   # show the map of a model file (no engine or
                                  # root needed)
    sudo ./tensortop doctor       # check what works on this machine

Start an engine, attach to it from a second terminal, and send it a prompt:

    llama-server -m FILE.gguf --no-repack
    sudo ./tensortop attach       # add --text to see the text as well

To see how the engine loads the model, let tensortop start it:

    sudo ./tensortop run /path/to/llama-server -m FILE.gguf --no-repack

| Command | Description |
|---|---|
| `tensortop` | List the running engines |
| `tensortop model FILE` | Show the map of a model file, or of the model in a llamafile |
| `tensortop attach [ENGINE]` | Trace a running engine. `ENGINE` is a PID or a process name, and can be omitted if only one engine is running |
| `tensortop run COMMAND` | Start an engine and trace it from the beginning. The engine runs as your user and gets no input from the terminal. When you press `q`, it is stopped together with everything that the command has started |
| `tensortop show [ENGINE]` | Print one line per tensor: its size, how much of it is in RAM, and whether the engine reads it from the mapped file or from a copy |
| `tensortop record -o FILE [ENGINE]` | Record without a screen. `attach` can record too, with `--record FILE` |
| `tensortop replay FILE` | Play a recording. `--pass N --print` prints one pass, as above |
| `tensortop report FILE` | Print how much of the model a recorded engine used, and how much RAM it needs |
| `tensortop doctor` | Check what works on this machine |

`attach`, `run`, `show` and `record` need root. `model`, `replay` and `report`
need neither root nor an engine. `sudo` removes most environment variables, so
specify those of the engine after it: `sudo CUDA_VISIBLE_DEVICES=0 ./tensortop
run ...`.

Ollama, LocalAI and the llama.cpp router start one engine per model. Attach to
this parent process, for example `ollama`, and tensortop switches to the engine
that is working. If a server unloads its model while it is idle and loads it
again later, the map keeps its history.

If an engine has copied the model to RAM instead of mapping the file, tensortop
looks for the path of the file on the engine's command line and in its memory, for
example if `llama-server -hf` has selected it. If it says that it didn't find the
model or the encoder, pass the file with `--model FILE`.

Recordings only contain text if you use `--text`. Keep them private in any case:
part of a conversation can be reconstructed from the experts it used.

## How it works

tensortop combines two sources of information: the engine knows which tensors it
uses, and the kernel knows which parts of the model file are in RAM.

**The engine.** llama.cpp builds a compute graph for each pass. The graph lists
every tensor that the pass will read, and during the pass the engine stores the
selected experts in one of its nodes. tensortop places eBPF probes on the
functions that run the graph, and reads the graph from the engine's memory.

**The kernel.** The page cache shows which parts of the file are in RAM, and
probes on the page cache report every page that is read from disk or evicted.
Direct I/O bypasses the page cache, so tensortop has separate probes for it.

Before tensortop shows a pass, it checks that the tensors come from the model
file. If the engine has mapped the file, each tensor in the mapping has to be at
the right offset. If tensortop only knows the path of the file, the names, types
and sizes of the tensors have to be the same. If a check fails, tensortop says so
and shows less. Values that it can't determine are shown as unknown. It never
guesses.

## Supported configurations

| Engine | Tensors used | Experts used | In RAM | From disk |
|---|---|---|---|---|
| llama.cpp on the CPU with `--no-repack`, llamafile, and KoboldCpp with `--usemmap` | yes | yes | yes | yes |
| llama.cpp on the CPU with default options (x86) | yes | yes | yes, but about three quarters of a 4-bit model are repacked copies | yes, for the rest |
| ik_llama.cpp on the CPU | yes | yes | yes | yes, but with `-rtr` only while loading |
| Ollama 0.30 or newer without a GPU, KoboldCpp without `--usemmap`, and LLamaSharp with its default `LoadMode` | yes | yes | yes, but almost everything is a copy | only while loading |
| llama.cpp or Ollama with the whole model on a GPU | as listed in the compute graph | no | only that they are on the GPU | only while loading |
| llama.cpp with a MoE model that doesn't fit on the GPU. By default it keeps the experts of some layers in RAM | yes | in these layers | for these experts | for these experts |
| llama.cpp with `--cpu-moe` (all experts in RAM, everything else on the GPU), or with `--override-tensor` for some of the expert tensors | yes | yes | for the expert tensors in RAM | for these tensors, with `--load-mode mmap` |
| Any other program that maps a GGUF file, and llama.cpp without symbols | with [`--accessed-bits`](#engines-whose-passes-cant-be-traced) | with `--accessed-bits` | only the file, not copies of its tensors | yes, per second instead of per pass |

The rows without a GPU are tested with these programs:

| Program | Tested versions |
|---|---|
| llama.cpp | The official releases b13710, b13876, b13880 and b13885, and five older ones, the oldest of which is b4120 (November 2024). The packages of Homebrew, Nix, Arch Linux, Debian unstable and openSUSE Tumbleweed (1.2.0), conda-forge (b13842), Fedora 45 (b9840) and Ubuntu (b8681). Builds from source with GCC and clang, including a statically linked one |
| ik_llama.cpp | Five commits, from 869557c8 (November 2025) to f68c64b (December 2026) |
| Ollama, KoboldCpp, LLamaSharp | 0.40.26, 1.127.1, 1.1.2 |
| llamafile | 0.10.0 to 0.10.7, with the model in a separate file or inside the llamafile |
| Programs that behave like llama.cpp with default options | llama-cpp-python 0.3.38, node-llama-cpp 3.22.5, text-generation-webui 4.9, LocalAI 5.3.1, and the engines of Jan 0.8.8, Tabby 0.32.0, RamaLama 0.26.0 and Docker Model Runner 1.2.11 |
| Programs in the last row of the table above | A statically linked llama.cpp without symbols, the Python package of GPT4All (2.8.2) and a small test program |

Versions of llama.cpp before b4111 and of ik_llama.cpp before 869557c8 have
other data structures, so they belong in the last row as well. The same applies
to llamafile 0.9.3, the last version before 0.10.0.

The rows with a GPU have not been tested on a real one, only with a software
driver for Vulkan, the four newest releases of llama.cpp in this list and small
models. For Ollama and AMD's driver, they are based on the source code. Other GPU
drivers have not been examined.

An engine in a container works too, if tensortop runs outside of it. We tested
this with the engine of RamaLama in a container of Podman, and with the one of
Docker Model Runner in separate namespaces, but not with Docker. An engine that
runs from an AppImage also works. If it is statically linked, it counts as an
engine without symbols.

On the CPU, a llamafile works like llama.cpp, whether the model is inside it or
in a separate file. It wasn't tested with a GPU. If it contains several models,
all of them are listed, also those that the engine hasn't loaded. `tensortop
model` can show a model inside a llamafile as well. A split model inside a
llamafile isn't supported.

GPT4All is in the last row, because it loads several builds of ggml at once.

We also compared the results with the pages of the model file that llama.cpp
b13880 accesses, for small generated models of 179 of its 193 architectures. On
the CPU, tensortop reported exactly the tensors and experts that the engine read,
with one exception: if a prompt uses several adapters of Granite Switch,
tensortop counts all of them in the last layer, although some of its matrices may
not use them. With the software driver for Vulkan, it reported the same tensors
as on the CPU.

### Engines whose passes can't be traced

For an engine in the last row, the map normally only shows which parts of the
model file are in RAM. With `--accessed-bits`, it also shows which tensors and
experts the engine accesses:

    sudo ./tensortop attach --accessed-bits PID

The CPU sets a bit in the page table when it accesses a page. Four times a
second, tensortop checks this bit for one page of each tensor and expert, and
then clears it. So the map shows what was accessed in the last quarter of a
second, instead of what a pass used.

If the map shows an access, there was one. We compared the results with the
traced passes of OLMoE in llama.cpp, and in 403,000 checks of unused experts,
none was reported as accessed. But tensortop doesn't find every access:

- **It only checks the mapped file, not copies.** With default options on x86,
  llama.cpp repacks most 4-bit tensors and then only reads the copies. A message
  below the map says how much of the model was never accessed. Start llama.cpp
  with `--no-repack` to avoid the copies.
- **A huge page can contain several experts**, but it has only one bit. The map
  then shows them as unknown. The kernel uses huge pages of 2 MiB for a file if
  the disk had a large read-ahead when the file was read. With the default of
  128 KiB, all used experts were found, and with 8 MiB between 1 and 18 %,
  depending on the run. `cat /sys/block/sda/queue/read_ahead_kb` prints the value
  for the disk `sda`.
- **Since Linux 7.2, the kernel also merges the pages of a running engine** into
  huge pages if `/sys/kernel/mm/transparent_hugepage/enabled` is set to `always`,
  as on Arch and CachyOS. With a model of 0.8 GB, 78 % of the used experts were
  found after two minutes and none after nine. If the setting was changed to
  `madvise` before the engine started, all were found.
- **If the model doesn't fit into RAM**, the kernel clears the bits as well. With
  2.5 GiB of RAM for the 3.9 GiB of OLMoE, 95 % of the used experts were found and
  5 % were missed. Small tensors, such as norms, are mostly unknown in this case.

This needs Linux 6.10 or later with idle page tracking, and `tensortop doctor`
checks it. Ubuntu, Fedora, AlmaLinux, NixOS and Arch Linux have idle page
tracking, Debian and openSUSE don't. CachyOS has it too, but hides the kernel
addresses that tensortop needs, even from root. `sudo sysctl
kernel.kptr_restrict=1` shows them to root until the next restart. The option is
off by default because it made the engine about 1.5 % slower, and because the
kernel uses the same bits to decide which pages to evict.

## Limitations

- **Passes can only be traced in engines based on ggml**, the library of
  llama.cpp. tensortop finds its functions by their symbols, and a statically
  linked engine loses them if it is stripped. It also reads the machine code of
  some functions to check how the engine stores its data, and doesn't understand
  the code of a debug build. For such engines, and for any other program that
  maps a GGUF file, the map shows which parts of the file are in RAM and what is
  read from disk, but not what a pass uses. `--accessed-bits` is a [partial
  replacement](#engines-whose-passes-cant-be-traced). `tensortop` only lists
  these programs if their name contains `llama` or `ggml`, but you can attach to
  any of them by name or PID.
- **No GPU memory accesses.** AMD's driver has no interface to monitor them. If
  the experts are in GPU memory, tensortop can't tell which ones were used. With
  `--cpu-moe`, llama.cpp keeps them in RAM, and tensortop shows which ones a pass
  uses. This includes prompts of 32 tokens or more, for which llama.cpp uploads
  the used experts to the GPU. It's enough if one of the three matrices of each
  expert is in RAM, for example with `--override-tensor
  "ffn_(up|down)_exps=CPU"`.
- **The contents of llama.cpp's expert cache are only known for short passes.**
  With `--moe-cache-mib`, the engine keeps copies of some experts in GPU memory.
  For passes of up to 32 tokens, which includes text generation, tensortop shows
  which experts were in this cache. In longer ones, and if the cache has too few
  slots for the experts of all tokens, the engine doesn't look up every layer.
  The totals such as "in RAM" describe the tensors from which the engine fills
  the cache, not the cache itself. With CUDA or ROCm, the GPU can look up the
  experts of a short pass itself. Both the used and the cached ones are then
  unknown, unless the engine runs with `LLAMA_MOE_CACHE_IN_GRAPH=0`. Recent
  versions can also keep experts in a second cache in RAM
  (`--moe-cache-host-mib`), which tensortop doesn't show.
- **No times for the parts of a long prompt on a GPU.** llama.cpp splits a long
  prompt into several passes and hands them to the GPU without waiting in
  between, so tensortop can't see when the GPU finishes each of them. The first
  pass after attaching has no time either. All later passes that generate text
  have one.
- **No disk reads for repacked weights.** With default options on x86 and
  without a GPU, llama.cpp repacks most 4-bit weights into anonymous memory at
  load time and only uses these copies. tensortop shows which parts of the
  copies are used, but they are never read from the file again. Use
  `--no-repack` to see disk reads. Also, with default options the engine can't
  run at all if there is less RAM than the copies need, unless the system has
  swap.
- **On ZFS, disk reads are an upper bound.** ZFS has its own cache, the ARC, in
  addition to the page cache. When it copies a page of the model from there, the
  kernel reports the same event as for a disk read, so tensortop marks all reads
  from ZFS with `≤`. A tensor that is only in the ARC counts as not in RAM. Loading
  a model without mmap (`--load-mode none` and `dio`) isn't shown, because ZFS
  doesn't use the page cache for that. Reads from swap or other files aren't shown
  either, because the kernel's counter contains many reads from ZFS twice.
- **Direct I/O is only traced on file systems that report it**, such as ext4,
  XFS, Btrfs and F2FS. On others, such as exFAT and NFS, these reads count as
  "other data", because tensortop can't tell which tensors they belong to. This
  affects llama.cpp with `--load-mode dio`, its expert cache (`--moe-cache-mib`,
  for machines with a GPU) when RAM is short, and Ollama with AMD's ROCm on
  integrated GPUs while it loads a model.
- **The start of a load is missing with Ollama and LocalAI.** They start a new
  process for each model, and tensortop first has to find it. In a test with
  Ollama and a model of 0.8 GB, the first 20 % of the disk reads were missing.
  With very small models, the first passes can be missing too.
- **No text with ik_llama.cpp.** `--text` isn't available there.
- **No encoder passes with Ollama's older model format.** In this format, the
  encoder for images is in the same file as the text model, and its tensors have
  other names than in llama.cpp. tensortop shows the passes of the text model and
  a message that those of the encoder can't be traced.
- **Parallel requests are not separated.** A server can process several requests
  in one pass. The map is correct for the pass, but not for a single request. If
  the pass contains a prompt, the report also counts the generated tokens of the
  other requests as prompt tokens.
- **A file system that doesn't respond can block the search for engines.** To
  find them, tensortop reads the memory of every process. This can hang if one
  of the programs is on a FUSE or network file system whose server is gone.
  Specify the PID of the engine to avoid the search.

## Requirements and overhead

tensortop needs Linux on x86-64. It is tested with the kernels of Ubuntu 24.04
(6.8) and 26.04 (7.0), Debian 13, AlmaLinux 10 and openSUSE Leap 16 (6.12), NixOS
26.11 (6.18), Fedora 43 and Arch (7.3), and CachyOS and openSUSE Tumbleweed (7.4),
and with models on ext4, XFS and Btrfs. For ZFS, see the
[limitations](#limitations).

RAM usage and disk reads need at least Linux 6.4. On Linux 6.1, the kernel of
Debian 12, only the tensors, experts and text of each pass are available. On
kernels older than 6.8, we only ran a part of the tests.

It needs root because it loads eBPF programs and reads the memory of another
process. It also works with Secure Boot, but not if the kernel was started with
`lockdown=confidentiality`, which forbids eBPF programs to read kernel memory.

It never modifies the engine's data, and only stops an engine that was started
with `tensortop run`. While it is attached, the kernel keeps breakpoints in a
few code pages of the engine. They are removed when tensortop exits. A small page
that the kernel maps for them remains until the engine exits.

The overhead is small. On a virtual machine with 7 CPUs, one pass of the model
above takes 53 ms when it is completely in RAM. Tracing made no measurable
difference, most likely less than 0.7 %. The overhead per pass is about the same
on a faster machine, so its share is larger there. For a model with 48 MoE
layers it was 0.46 ms per pass, most of it for tracing the experts.
`--no-experts` reduces that to 0.1 ms. If the engine uses its expert cache,
reading the contents adds about 0.01 ms per MoE layer.

These numbers are for llama.cpp. In ik_llama.cpp, every thread calls the traced
function once per expert, so tracing the experts costs more: with 24 MoE layers
and 3 threads, a pass of 18 ms took 0.5 ms (2.9 %) longer.

## Next steps

1. **Observe**: test with real GPUs.
2. **Measure**: the speed with less RAM for larger models.
3. **Act**: share the results with the developers of the engines.

## Related work

- [ProfInfer](https://arxiv.org/abs/2601.20755) is the closest. It also attaches
  to an unmodified llama.cpp with eBPF, and records operations by name, expert
  numbers and page faults that went to disk. It is a profiler: the data is
  analyzed after the run, and it doesn't show which tensors are in RAM.
- [colibri](https://github.com/JustVugg/colibri) is an inference engine that
  draws a live map of its own experts, their use and their location. It only
  shows itself, and only experts.
- [Nabu](https://github.com/Steallarblade/Nabu) is a desktop app that shows the
  matrices and experts of a layer while they are computed. It needs its own
  patched llama.cpp and doesn't show where the data is stored.
- [moepager](https://github.com/shreshth006/moepager) watches which experts of a
  model file are read from disk, and prefetches the rest of an expert as soon as
  part of it is requested.
- [mlxtop](https://github.com/maximpri/mlxtop) is a live terminal monitor for
  inference engines. It shows memory, paging and tokens per second, but no
  tensors. On macOS it detects when a model is read from disk. On Linux it
  estimates this from a system-wide counter.
- [llm-visuals](https://github.com/DingoOz/llm-visuals) is a live terminal
  monitor for inference servers. It shows real expert numbers only with a
  patched server. It also shows the disk reads of the whole server, but not
  which tensors they belong to.
- [SparSEEty](https://arxiv.org/abs/2608.02995) and
  [MoEcho](https://arxiv.org/abs/2508.15036) are security papers. They observe
  from outside which weights or experts are used, and reconstruct text from
  that.
- llama.cpp has [its own expert
  cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md)
  for machines with a GPU, and can log which experts were used while the cache
  is enabled.
- [vmtouch](https://github.com/hoytech/vmtouch),
  [wss](https://github.com/brendangregg/wss) and
  [damo](https://github.com/damonitor/damo) show which parts, or how much, of a
  file or a process are in RAM or in use, without knowing what the data means.

We are not aware of another published tool that attaches to an unmodified engine
and shows every tensor live, together with its location.
