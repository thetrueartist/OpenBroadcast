# Changelog

## 1.1.28 (experimental)

1.1.27 on the RX 9070 XT: every stage passed. With RDNA4's matrix instructions all seven of NVIDIA's
models give the same output byte for byte as without them; video noise removal took 24.8 ms a 720p
frame where it took 41.5, and the other models measured slower with them on
(`docs/nvidia-runtime-parity.md`, "Hardware run of 1.1.27").

* **The matrix instructions for every int8 model, not noise removal alone (still experimental, still
  off by default).** The kernels of GreenScreen, face detection and eye contact can pass their loop
  by when there is nothing to do, and because of that way round it the compiler converted their
  accumulators from RDNA4's layout to NVIDIA's in every iteration, which cost what the instructions
  gave. ZLUDA patch 0015 keeps them in RDNA4's layout there too, and makes each conversion with as
  many cross-lane permutes as a lane has registers to give: 8 for a pair of accumulators where it
  took 64, 4 for a matrix of inputs where it took 8.
* **The instructions could give wrong results for programs unlike NVIDIA's.** Rereading the pass, and an
  independent review of it, found six shapes of code in which lanes part and come together again
  where it converted values with some lanes missing, took lanes' values from different iterations for
  one matrix, or let a lane that had no say decide for the others. None of NVIDIA's
  kernels that were read has one of them, and all seven models' outputs were right on the GPU. Each
  is corrected and has a test kernel that 1.1.27's pass gets wrong; `compat/matrix_probe/simt_ir.py`
  now runs lanes that take different ways, so those kernels' results are checked and not only their
  code, and `wmma_fuzz.py` looks for more with random kernels.
* The file probe for NVIDIA's model packages no longer takes a short valid stream that random bytes
  happen to contain for compression (one random file in four hundred).
* **The hardware test's matrix stage can tell a difference from its own error.** It timed each way
  once, one after the other, and SuperRes, whose code is the same both ways, came out 1.8 times
  apart. Each way is now timed twice, in turns, each time in a new worker with its models warm, and
  the two models with none of the multiplies say how far apart one thing measures twice: only a
  larger difference is called faster or slower. The performance stage warms a model before it counts
  frames as well.
* ZLUDA's compiler changed, so each model is prepared again once after the update.
* A claim in 1.1.27's notes was wrong: that most of the other int8 kernels' loops were a fifth to a
  half of what they were. The count compared main loops with side loops
  (`docs/nvidia-runtime-parity.md`, "Offline runs of 1.1.27").

The translator does not change (its CI is still stopped by the account's billing).

## 1.1.27 (experimental)

1.1.26 on the RX 9070 XT: every stage passed and the pictures are the same bytes again; with auto
frame, the key light and background blur on, the camera keeps its 25 frames a second (30 ms a
frame, was 46). Its matrix probe read how RDNA4's matrix instructions lay out their data and a
multiply of random matrices confirmed it. This release uses what it read.

* **Video noise removal on RDNA4's own matrix instructions (experimental, off by default).** 34 of
  noise removal's 43 ms a 720p frame are NVIDIA's int8 convolution, whose tensor-core multiply
  ZLUDA emulated on RDNA4: four dot products and a gather of rows and columns from other lanes for
  each output, and the gathered values filled the registers until they spilled. ZLUDA patch 0014
  makes it `v_wmma_i32_16x16x16_iu8`, two of NVIDIA's multiplies for one pair of RDNA4's, with the
  accumulators kept in RDNA4's layout from one iteration of the loop to the next. In that kernel's
  main loop 4,036 instructions become 726 (1,024 dot products and 480 lane permutes to 32 matrix
  instructions and 176 permutes; spill accesses 907 to 1); in the 44 modules of NVIDIA's runtimes
  with that multiply, most kernels' loops are a fifth to a half of what they were. Settings ›
  Effects engine › **RDNA4 matrix instructions** switches it on (Radeon RX 9000 only; it applies
  after a restart, and the first use compiles NVIDIA's int8 models again, a few minutes).
  Checked without a GPU: the convolution's 720p launch run on a CPU from the compiled code leaves
  every byte of memory as without it, Denoising's whole picture is the same bytes, and test kernels
  shaped as NVIDIA's give `mma.sync`'s results lane for lane (`compat/matrix_probe/wmma_check.py`).
  Off, 324 of the runtimes' 325 modules compile to the same code as with 1.1.26's ZLUDA, and the
  other to the same assembly (`docs/nvidia-runtime-parity.md`, "Offline runs of 1.1.27"). An
  independent review of the new pass found five ways it could compute wrong results or fail, all
  about code that only some lanes run or that is never reached; each is corrected and tested. It
  stays off by default until it has run on an RDNA4 GPU.
* **The hardware test has a matrix stage.** Each of NVIDIA's models runs in a worker with the
  instructions and in one without, the same input both ways: the output must be the same bytes
  (the multiply is of integers, exact either way), and the report puts the two times side by side.
* ZLUDA's compiled modules are now kept for its LLVM passes too, which changed: each model is
  compiled again once after the update, as after 1.1.22.
* `compat/mockcuda` runs ZLUDA's optimized IR for the modules with that multiply
  (`EXEC_IR=opt`), and `compat/matrix_probe/simt_ir.py` runs one wave of it lane by lane.

The translator does not change (its CI is still stopped by the account's billing).

## 1.1.26 (experimental)

1.1.25 on the RX 9070 XT: every stage passed, "performance: pass" among them, the export was
whole and the computer stayed up. The model checks gave the same numbers and the six pictures
are the same bytes as 1.1.21's (`docs/nvidia-runtime-parity.md`, "Hardware run of 1.1.25"). What
the evening's log shows is a camera at 25 frames a second coming out at 21 to 22 with auto frame,
the key light and background blur on: 46 ms a frame, 33 of them under the key light's name. This
release is about those 46 ms.

* **The matte crossed between the application and NVIDIA's worker three times a frame.** The key
  light is OpenBroadcast's own effect and needs the person matte, which NVIDIA's GreenScreen
  makes in the worker. The matte came back as floats (8 MB of a 1080p frame, converted from the
  bytes GreenScreen writes), and went to the worker again with the frame for the blur, where it
  was converted back. Now it comes back once, as the bytes it is (2 MB), and NVIDIA's runtime
  keeps it in GPU memory: the background effect after the key light runs as one pass in the
  worker that is sent the frame and the matte's tag. A matte the worker no longer holds (it
  started again, another caller's matte replaced it) is refused by name and made again; another
  frame's matte is never used in its place. With super resolution or another NVIDIA effect in
  the same pass, GreenScreen no longer runs twice for one frame.
* **A frame has one matte, in the mode the background effect is set to.** The key light asks for
  the matte before the background effect does and has no mode of its own, so with the background
  on *Performance* the matte was made in the quality mode all the same. It is made in the
  background's mode now, whichever effect asks first.
* **NVIDIA's blur is no longer reported over a matte that is not NVIDIA's.** When GreenScreen
  fails, the matte is OpenBroadcast's until NVIDIA's is asked again; NVIDIA's blur or compositing
  over it was shown as NVIDIA's "GreenScreen matte, BackgroundBlur". Such a frame is
  OpenBroadcast's throughout, and its card says why.
* **The key light's own work is less than half of what it was** (29 to 12 ms a frame at 1080p on
  the build machine, a slower CPU than the tester's): the last step made a float copy of the
  whole frame and went over it twice more, where one saturating multiply does. The picture is
  the same to one level in 255.
* The hardware test's report said of one stage that "other programs used 12.1% of the GPU's
  compute engine": the program was the test's own worker, started by the stage before. A worker
  the test started is the test's in every stage, also when Windows gives it a process id an
  earlier worker had. GPU counters are read on a Windows whose region writes a decimal comma.
* **A slow model load can be explained next time.** Eye contact took 54 s to load that evening
  where it takes ten in the test, and the export could not say why. Each worker's own log now
  has every model's load time and every call that takes more than two seconds inside it, and
  the application's once-a-minute memory line has the GPU's memory: its own in use, and what it
  borrows of the computer's.

* **The hardware test reads how this GPU's matrix instructions lay out their data.** 34 of the
  42 ms of a Denoising frame at 720p are one kernel, NVIDIA's int8 convolution, whose tensor-core
  instructions ZLUDA runs through a software stand-in on RDNA4 (it uses AMD's hardware matrix
  instruction on RDNA3 only). RDNA4 has matrix instructions of its own; which element of a matrix
  they keep in which lane's register is not published. The performance stage ends with a probe
  that finds out (`openbroadcast/validation/matrix_probe.py`, `compat/matrix_probe`): a kernel of
  one instruction, fed one element at a time, then a multiply of random matrices that has to come
  out as the tables say. It runs in a process of its own with AMD's runtime alone, changes no
  result of the test, and nothing in use depends on it: it is what the next step for noise
  removal's and super resolution's speed needs to know.

Nothing in NVIDIA's models, the translator or ZLUDA changes, and no model is compiled again.

## 1.1.25 (experimental)

1.1.24 on the RX 9070 XT: the test ran, the export was written with the camera on, and the
computer stayed up. Every model check passed with the same numbers, and the GPU's six pictures
are the same bytes as before the compiler change of 1.1.22. What the run and the evening's log
show is in `docs/nvidia-runtime-parity.md` ("Hardware run of 1.1.24"); what this release changes
because of it:

* **Video noise removal looked worse than none.** Live, when NVIDIA's Denoising does not keep
  up, it is given a smaller picture and the result is resized. It had gone down to 640×360 of a
  1920×1080 camera: it measured itself against thirty frames a second where the camera sent 25,
  counted the application's own resizing in NVIDIA's time (38 ms "for Denoising" at 540 lines
  were NVIDIA's 22), and had 360 lines to go to. It now measures NVIDIA's call against what the
  camera delivers, and how small the picture may get is a choice on the effect's card, **Detail**:
  *Full* (the frame's own size always, however slow), *Balanced* (never under 720 lines; the
  default) and *Fast* (down to 540). Never 360. On an RX 9070 XT, Balanced at 1080p is about
  40 ms a frame for Denoising where Fast is 22 and Full 89.
* **The hardware test said FAILED when everything had passed.** The performance stage's audio
  timing asked for a block right after its own model had loaded and was told, as the microphone
  would be, to come back. It waits for those first blocks now; a block that comes late among the
  five hundred it times is counted and fails the line.
* **The test has the GPU to itself, this time.** 1.1.23 ended NVIDIA's workers for the test; in
  NVIDIA preferred mode the camera's effects went on, on OpenBroadcast's own models, on the same
  GPU (13% of it in this run). Every effect is paused while the test runs: the camera and the
  microphone pass through, each card says why, and all of it comes back afterwards. A call that
  was under way when a worker was ended on purpose says so, where it said "stopped with exit
  code 1".
* The report no longer names the stage's own worker as another program on the GPU.
* **Super resolution says what it does**: "SuperRes x2: 1920x1080 to 3840x2160". (At that size
  it is 58 to 77 ms a frame on this GPU, and the preview, at most 1600 pixels wide, cannot show
  the difference.)

Nothing in NVIDIA's path changes, and no model is compiled again.

## 1.1.24 (experimental)

The export took the computer down a second time, from the same run.

* **The preview's pictures queued without limit behind a busy interface.** The camera's thread
  sent the interface a picture for the preview as a signal with every frame, up to thirty a
  second and 4 to 6 MB each, and each waited in the interface's queue until the interface got to
  it. An interface that was busy for ten seconds had 1.7 GB of them (measured, a 1600-pixel
  preview); one busy for a minute, ten gigabytes, beside three NVIDIA workers. Until 1.1.23 the
  export ran in the interface's thread: reading and cleaning tens of megabytes of logs and going
  through the sixteen hundred files of a recorded trace. The camera was running at this export,
  and at neither of the two earlier ones that worked. One picture waits now, the latest (16 MB for
  the same ten seconds), whatever holds the interface up: an export, a folder being deleted, a
  worker being stopped.
* **If it is something else, the next export says what.** What Windows recorded about stop
  errors, restarts and display driver resets is the first thing written. Each step is written to
  a trail on the disk before it is taken, and an export that finds the trail of one that did not
  finish puts it at the front of its zip. The application's log has its own and the computer's
  memory once a minute, with a warning when either is short.
* **Nothing opens by itself after an export.** The folder is shown by a button, so that what
  happens after the last file is written is only what was asked for.
* The counters ignore a value that is no percentage (typeperf wrote 1.6e12 in one run).

That the queue is what took the computer down is what the code and the three runs point to; it
is not proven. Nothing in NVIDIA's path changes, and no model is compiled again.

## 1.1.23 (experimental)

1.1.22 on the RX 9070 XT: every stage of the hardware test passed. The translator's stage, 89 of
103 until now, is 101 of 103 with the two left named as errors of the test, and nine of nine
forced variants: ZLUDA patches 0011 and 0012 do on the GPU what they did offline. Every model
check gave the numbers of 1.1.21 to the last digit, with the compiler changed between them. Video
noise removal runs at 41 frames a second at 720p and 1080p (25 and 12). Then the computer went
down as the export was started, and the export came back without the application's own logs.
Figures and what can be read from them are in `docs/nvidia-runtime-parity.md` ("Hardware run of
1.1.22").

* **An export that a crash cannot empty.** It was written in the order of the files' names: the
  test's files, then the application's logs, then the pictures, and nothing was sure to be on the
  disk until all of it was. What survived had no directory and stopped before the logs that
  would have said what happened. The report and the application's logs are now written first,
  every file is flushed to the disk before the next is read, and one that cannot be read is named
  and passed over. Of a very long log the export has the end (the translator's had grown to
  33 MB, read whole in the interface's thread). The export runs in the background and says
  what it is at.
* **What Windows recorded about it.** The export includes the System log's stop errors, restarts
  without a shutdown and display driver resets of the last seven days, and the Application log's
  crashes and hangs of this application's own processes and of the GPU's software, with the
  computer's and the user's names removed like everywhere else. No other program's entries.
* **A session that did not end is said in the log** of the next one.
* **The hardware test measures the GPU alone.** In 1.1.22's run the application's own effects
  took 40% of the GPU while the test timed NVIDIA's models, and their three workers held a third
  of its memory beside the test's: the figures were short by that, and 1.1.21's, taken with the
  effects idle, were not comparable with them. NVIDIA's effects are now paused while the test
  runs and start again when it ends; their cards say why. The report says what other programs
  took of the GPU during a stage, when the computer's memory was nearly used up, and when the GPU
  borrowed the computer's.
* **The translator's log no longer grows for good**: cut to its latest lines when the application
  starts, once it has passed 24 MB.

Nothing in NVIDIA's path changes: the same ZLUDA patches and translator build as 1.1.22, so no
model is compiled again after this update.

## 1.1.22 (experimental)

1.1.21 on the RX 9070 XT: all ten model checks passed again, NVIDIA's SuperRes ran on the GPU
for the first time, and the speed figures are in `docs/nvidia-runtime-parity.md` ("Hardware run of
1.1.21"). In use, every model was still loaded again whenever an effect was switched on. The
application's log says why, and it is the first item here.

* **The NVIDIA engine was still being ended, by the microphone.** Six times in a morning:
  an effect was switched on, its model loaded, and within two seconds "the NVIDIA worker did not
  answer process within 0.5 s; stopping the worker". A block of audio had waited half a second
  behind the new model's first frames. 1.1.21 only excused a call that was behind a *load*; the
  first frames after one take as long, and nothing is loading then. The engine was ended, started
  again, and every effect loaded its model again: "all the models load again when I turn on an
  effect". A late answer is now only late: the call is given up, the effect carries on as its
  mode says, and the answer is dropped when it comes. The engine is ended only when it has owed
  an answer for thirty seconds with nothing loading in that time. A frame of the live camera
  waits one second for its answer where it waited three: a busy engine costs a frame its effect,
  not the camera its picture.
* **A model that was asked for at the wrong moment failed on the spot.** "NVIDIA's GreenScreen did
  not load after 0.0 s: NVIDIA's runtime is loading a model": a load that found an answer still
  owed on its connection gave up, and the effect ran on OpenBroadcast's model for the next half
  minute. A load now waits.
* **A process for each of NVIDIA's runtimes.** Audio, video and AR each have a worker process of
  their own. In one process, loading a model holds NVIDIA's runtime and the driver for seconds at
  a time: switching on super resolution, whose model took a minute to load, put noise removal and
  background blur on their stand-ins for that minute, and the microphone's effects with them. A
  load in one process does not hold up another's calls, and if one of them is lost the other two
  keep their models. (Effects of the same runtime still wait for each other: background blur waits
  while super resolution loads.) ZLUDA patch 0013 goes with it: ZLUDA's cache of compiled code set
  no busy timeout, so a lookup that met another process's write failed at once and the module was
  compiled again for nothing.
* **NVIDIA's defaults.** Video noise removal has two strengths in NVIDIA's model and nothing
  between: 0, "a weak effect, which places a higher emphasis on texture preservation", NVIDIA's
  default, and 1, "a strong effect, which places a higher emphasis on noise removal". The
  application had a slider from 0 to 1 that started at 0.6, which is the strong one. It is now a
  choice of Low and High and starts at Low. Room echo removal starts at full strength, as NVIDIA's
  own samples run it (it was 0.8); noise removal, background blur (0.5) and the green screen's
  quality mode already were NVIDIA's. A setting that was still at the old default follows; one
  that had been changed is kept.
* **The camera, not the effects.** "Effects can't keep up with the camera" appeared every two
  minutes while the effects took 17 ms a frame. The webcam was sending 12.5 frames a second where
  it was opened at 30, as webcams do in low light. The application now compares what goes out
  with what the camera sends, and says once when the camera itself is slow, and why.
* **Video noise removal keeps up.** NVIDIA's Denoising takes 40 ms a 720p frame and 80 ms a 1080p
  one on the RX 9070 XT, nearly all of it in one convolution that ZLUDA runs without the GPU's
  matrix instructions. Live, when it takes longer than a frame for a second, the effect gives
  NVIDIA's model a smaller picture (540 lines, then 360) and scales the result back, and its card
  says so. Files are always done at full size.
* **The hardware test's translator stage.** Of the fourteen results that were not "ok" in 1.1.20
  and 1.1.21: seven were kernels that did not launch their global-memory variant (ZLUDA patch
  0011: the key of a kept translation left out the limit those runs force); three were denormal
  modes ZLUDA left wrong (patch 0012: doubles, `.ftz` rounding, `.ftz` min and max); four are
  errors of the test itself, which it expects of any GPU (a NaN as a 64-bit integer, a sum judged
  where it cancels, a cell every thread writes). Those four are corrected in the translator and
  arrive with its next build; until then the stage names them with the reason and does not hold
  them against the GPU.
* **The hardware test's performance stage** times eye contact beside a video effect in two worker
  processes, as the application now runs them, and says so in its report. Noise removal is timed
  once it has chosen the size it gives NVIDIA's model, not across the change.
* **The microphone's effect could stop while its card said NVIDIA.** After a model has loaded the
  effects are rebuilt. An audio effect whose connection still owed it an answer (a block given up
  behind that load) had its settings refused as "loading"; the rebuild failed with "Failed to
  update effect", and the microphone passed unprocessed until one of its controls was touched.
  This is older than 1.1.21. Settings and a reset now wait for the connection and go before the
  next block.
* **A model at another size was loaded again inside a frame.** NVIDIA's runtime keeps one frame
  size of a model, and the application went on counting the earlier size as loaded: the next frame
  at that size was sent as an ordinary frame, and waited for a model load. It is loaded as a load,
  in the background. Noise removal, which is what changes size, keeps its smaller picture when it
  is switched off and on (trying the frame's own size again cost two loads each time).
* **A frame a little slower than its limit never arrived**: given up, worked out by the GPU all
  the same and dropped, every time. The frame after a late one is given as long as the late one
  took and a quarter more, up to three seconds; past that the effect says how long NVIDIA's model
  takes for a frame, not that the runtime is busy.
* **A worker that hangs is ended after thirty seconds also while a model load waits for it** (the
  load waited its own quarter of an hour), and **a worker stopped while it was starting is
  ended** (the start finished with a process nobody had; stopped and started at once, there were
  two for one runtime).
* Video noise removal saved at exactly 0.5 showed Low while NVIDIA's model ran the strong one.
* With a worker for each runtime, a change of one (the video worker ready, or lost and started
  again) rebuilds only that side's effects: the microphone's models are no longer reset by it.

After this update every model is compiled once more the first time it loads (the compiler
changed): about a minute a model, once.

Offline, before this release: the application's own worker and its three-process service under
the new ZLUDA build against the mock AMD runtime; every one of NVIDIA's models (the video effects,
SuperRes, face detection, eye contact, the three audio models) executed on a CPU from the new
compiler's code, and every picture, recording and output file the same bytes as with the earlier
compiler; the translator's corpus executed on a CPU (104 of 104, and 101 with the compiler of
1.1.21: the three kernels patch 0012 corrects). Figures in `docs/nvidia-runtime-parity.md`
("Offline runs of 1.1.22"). None of it is a GPU.

## 1.1.21 (experimental)

1.1.20 on the RX 9070 XT: every one of NVIDIA's models passed its check (10 of 10), and the first
speed figures taken with nothing recorded ("Hardware run of 1.1.20" in
`docs/nvidia-runtime-parity.md`). In use it was worse than 1.1.19, and the cause was in 1.1.20's
own change: models load in the background now, and nothing had been done about the calls that
arrive while one does.

* **The worker was ended while a model was loading.** NVIDIA's runtimes under ZLUDA hold the
  driver's locks for seconds at a time while a model loads, and a call for another effect waits
  behind that: face detection took 250 ms a call on average while Denoising loaded, with the
  camera at one frame a second, and three times more than the three seconds a frame may take.
  The application took that for a stuck worker and ended it, with every model in it. A call that
  is behind a load is now given up after 50 ms (20 ms for a block of audio); the effect shows
  LOADING and runs as its mode says, the connection is asked again a second later, and the answer
  that comes late is dropped. The worker is ended only if it owes an answer for longer than the
  limit while nothing is loading.
* **Nothing started the worker again.** A camera's effects kept the dead worker's connections,
  asked them again every 20 s and got the same error until the application was restarted: "one
  fails, then the others". The service is now told when the worker is lost, starts a new one (at
  most three in five minutes) and the effects are rebuilt around it.
* **The reason shown was not the reason.** "stack overflow in NVIDIA's code while loading afx
  noise_and_echo_removal" was a line an earlier version's worker had written to the same log weeks
  before. The reason is now read from the part of the log the worker itself wrote, and a worker the
  application ended says so.
* **A block of audio behind a load** goes through a stand-in for that block (OpenBroadcast's
  model, or nothing in NVIDIA only mode) and the effect keeps NVIDIA's model; 1.1.20 would have
  put the effect on OpenBroadcast's model for the rest of the session.
* **Auto frame zooms further, and says what it is doing.** A face a quarter of the picture's
  height gave a crop of 1.3 times at the middle of the Zoom setting; it gives 1.6 now, and 2.6 at
  the top of the setting. The effect's card shows the zoom it holds, or that no face was found.
  NVIDIA's face detection through the application was run here on a portrait: its box and
  OpenBroadcast's own detector's differ by 4% in height, so both zoom alike.
* **Super resolution while NVIDIA's SuperRes is not there.** OpenBroadcast's own sharpened upscale
  took 147 ms a frame for 3840×2160, under five frames a second for the whole camera. Live, it
  now gives way to a plain resize when it is over 45 ms five frames running, and says so. The
  hardware test now times NVIDIA's SuperRes, which 1.1.20's did not.

Not changed, and measured on the GPU for the first time. **Loading:** the first load of a model
after an update compiles its GPU code, 43 to 85 s a model; after that a model loads in 5 to 20 s
each time the worker starts (the translated and compiled code is kept on disk; what remains is
NVIDIA's runtime building the model and AMD's loading 50 to 110 code objects into the GPU), and
stays loaded while the application runs. **Noise removal** runs at 26 frames a second at 720p and
12 at 1080p: one launch of one kernel, an 8-bit convolution written for NVIDIA's tensor cores at
full picture size, is 31 of its 41 ms a frame. The other effects keep up with a 30 fps camera.

## 1.1.20 (experimental)

1.1.19 on the RX 9070 XT: NVIDIA's models ran on an AMD GPU. All three audio models, GreenScreen,
Denoising, FaceBoxDetection and GazeRedirection passed their checks (7 of 8; "Hardware run of
1.1.19" in `docs/nvidia-runtime-parity.md`). What was wrong then was in the application, and is
what this release changes.

* **Background blur failed** on every GPU: the application set a model folder on NVIDIA's
  BackgroundBlur, which is a filter with no model, and NVIDIA's runtime refuses that (NvCV −2). The
  offline runs had used a harness program, which does not set one. The application itself now runs
  offline against NVIDIA's runtimes (`compat/mockcuda/exec/run_app.py`, and `compat/mockhip/
  run_zluda.py --app`): its worker process, bindings, proxies, video runner and hardware test. That
  reproduces the failure, and the fix.
* **The camera stood still** for 37 to 52 s the first time each NVIDIA video effect was used, and
  again whenever a setting needed another model: the camera's thread made the call that loaded the
  model. Models now load in the background. Meanwhile the frame is processed as the mode says
  (OpenBroadcast's model in NVIDIA preferred, unchanged in NVIDIA only) and the effect shows
  LOADING; NVIDIA's model takes over when it is in. A model stays loaded: going back to a setting
  used before loads nothing, and background blur's strength changes on the loaded effect.
* **Effects stayed on OpenBroadcast's models.** One failed call to NVIDIA's engine put the matte on
  OpenBroadcast's segmentation for the rest of the session; NVIDIA's engine is now asked again
  after 20 s. And at every start three audio models were loaded before anything of NVIDIA's was
  available, two and a half minutes during which every effect ran on OpenBroadcast's: the worker
  is now ready as soon as it answers, and an audio model is loaded when an effect first asks for
  it and kept afterwards.
* **Loading a model took 20 to 68 s even with everything cached.** ZLUDA started the translator
  program for each GPU module, about half a second each on Windows, 433 times in one test. ZLUDA
  now keeps what the translator returned and reads it back (patch 0008). Here, under Wine, with
  the ZLUDA build and the translator of this release: GreenScreen loads in 245 s the first time and
  in 2.8 s after that, with no start of the translator.
* **Less work for each frame.** An effect, the transfers into and out of it and NVIDIA's
  compositing are queued on one CUDA stream and waited for once a frame (each had a stream of its
  own, waited for after every step). Background blur, replacement or removal on its own is one
  call to the worker instead of two with the frame uploaded twice. A still background picture is
  sent and uploaded once, not with every frame.
* **The matte of a removed background crosses as bytes.** The worker converted NVIDIA's matte to
  32-bit floats and the application converted it back for the preview and the virtual camera:
  20 ms of a 1080p frame here. It is sent as it comes from NVIDIA's runtime.
* **A compiled module is kept for the compiler that made it** (ZLUDA patch 0010). ZLUDA keeps every
  GPU module it compiles and looked one up by its text, the GPU and ZLUDA's commit, which is the
  same for every build made from these patches: a computer that had run an earlier release went on
  using what that release had compiled, whatever had changed in the compiler since. The key now
  holds a hash of the compiler's sources. After this update each model is compiled once more, the
  first time it loads: minutes, in the background.
* **The hardware test measures real use.** A recorded run waits for the GPU after every kernel
  launch: the 75 ms a frame of the 1.1.19 report is that, not the speed of the effect, and it made
  the translator's kernel stage last over an hour (170 to 210 ms a launch; 2 µs without). The
  kernel stage now runs without it, and a new performance stage times what a user switches on, at
  720p and 1080p, in a worker that records nothing, with the worker's own account of where each
  frame's time went. One failed check no longer hides the ones after it (blur's failure hid
  compositing). The export includes the application's log, which now has a line every 15 s with the
  camera's mode, the frames a second in and out, each effect's time and engine.
* **Which kernels a frame's time goes to.** A program queues a model's kernels and waits once, so
  a frame's time could not be told apart by kernel. ZLUDA has a measuring mode for it (patch 0009,
  `ZLUDA_PROFILE_LAUNCHES`): every launch is made alone and timed. The performance stage runs
  each of NVIDIA's video and AR models twenty frames that way, in a worker of its own, and the
  report lists the kernels by the time a frame spends in them, with the launch calls (the
  driver's work on the processor) apart from the waiting (the GPU's).
* **The export has the test's pictures**: what NVIDIA's models made of the test's own drawn frame
  (nothing from a camera), so that a run on a GPU can be compared with the same frame run here.

Not changed, and known: file processing does not use NVIDIA's video models; one corpus kernel
(`atomic_return`) has an expectation that depends on the order threads run in.

## 1.1.19 (experimental)

No hardware result came back for 1.1.18. Instead of another round on a card, NVIDIA's runtimes were
run here, two ways (`compat/mockcuda` "Executing mode", `compat/mockhip`; evidence levels X and Z in
`docs/nvidia-runtime-parity.md`):

* **Executed on a CPU.** The mock CUDA driver now runs the kernels: each module is built as the
  patched ZLUDA builds it (translator, ZLUDA's compiler and GPU library), ZLUDA's LLVM IR is compiled
  for the host, and every block and thread of every launch runs, with warps, barriers, the lane
  exchanges, shared memory and its 64 KiB limit, stream capture and graphs. A launch can be
  snapshotted and replayed in the translator's independent PTX interpreter. AFX denoiser, dereverb
  and dereverb_denoiser, GreenScreen (with compositing), BackgroundBlur, Denoising, SuperRes,
  FaceBoxDetection and GazeRedirection ran end to end with correct output.
* **ZLUDA as shipped, HIP mocked.** `amdhip64_7.dll` replaced by a model of hipamd 7.1 written from
  its source: kernel look-ups against the code objects ZLUDA builds, launch limits, the 64 KiB of a
  block, device and function attributes, and the rules of stream capture. The ZLUDA build and the
  translator build of this release ran every effect above under it with no refusal. The 1.1.17 build
  ends in it where the RX 9070 XT did (`hipStreamEndCapture` does not return: three or more streams
  of a capture that wait for each other in a cycle).

Defects found that way, all in the translator (pinned build advanced):

* Kernels the run-time linker produced (`..._linkable_execute_kernel_trt`) were refused: every
  function with an `.nv.info` section was taken for a kernel, so a module's helper functions
  (`activation_4`, `__cuda_sm70_shflsync_idx_p`) were lifted as kernels and failed. Entry points are
  now the functions the symbol table marks as entries. Denoising and GazeRedirection ended with
  "TensorRT enqueue failed".
* `IMMA`/`HMMA` with a predicate after the accumulator: the accumulator is added only when the
  predicate holds, and is not read otherwise. Denoising's output was wrong.
* A machine-code kernel with static shared memory within the limit got no variant, though a launch
  can add dynamic shared memory to it (GazeRedirection: 49,152 + 49,152 bytes).

Also:

* The translator build can be pinned from the pre-release its CI attaches it to, when the CI run
  stored no workflow artifact.
* Workflow jobs hand their builds to each other through the workflow cache; artifacts are kept three
  days and are no longer required (an account's artifact storage can be full).
* `vfx_harness --mask` runs BackgroundBlur on a matte from a file (NVIDIA's own, from GreenScreen).
* The open models are downloaded from a named revision of their repositories. They were pinned by
  SHA-256 only, and the build stopped when the DeepFilterNet repository replaced its files.

Checked without a GPU only.

## 1.1.18 (experimental)

1.1.17 on the RX 9070 XT: NVIDIA's FaceBoxDetection ran for the first time, with noise removal and
room echo removal (3 of 6 stages). TensorRT's library is translated a kernel at a time as intended.

* GreenScreen and GazeRedirection ended with a device error after the same Winograd convolution
  kernel. Its 77 global loads and stores address memory through a register pair that the
  disassembler prints as one register; the translator used the low half only, so above 4 GiB every
  address was wrong. Its loads also carry a predicate after the address (the bounds check of the
  tap), which was ignored. Both are corrected in the translator (pinned build advanced). The
  predicate's meaning is not documented; it is read as for `LDGSTS` (load when true, zero otherwise).
* The combined noise and echo model crashed in `hipStreamEndCapture`: TensorRT captures its graph on
  seven streams, and AMD's runtime recursed without end. ZLUDA patch 0007 puts a capture that other
  streams join on the stream it was begun on. It replaces the host-side waits of 0004.
* The check mode logs 512 bytes of a kernel's first argument (192 before).

Checked without a GPU only.

## 1.1.17 (experimental)

From 1.1.16 on the RX 9070 XT: no launch reported a device error any more (the `cp.async` rewrite),
noise removal and room echo removal passed, and 97 of 103 translator kernel runs were as expected.
GreenScreen and FaceBoxDetection then stopped answering for 900 s inside `cuLibraryLoadData`:
TensorRT's kernel library, one module of 644 kernels with no PTX, was being translated whole (420
kernels translate; 122 MB of PTX, 260 MB with a shared-memory variant for each) and compiled.

* The translator (pinned build advanced) makes a variant only for a kernel that can need more shared
  memory than the target has: one whose shared memory the launch sizes, or whose static shared
  memory exceeds 64 KiB. None of that library's kernels can.
* ZLUDA patch 0005: a machine-code module of 1 MiB or more is translated and compiled one kernel at
  a time, when the kernel is looked up (`--only`). One kernel of that library: about 1 s to
  translate, 4 s to compile, cached afterwards.
* ZLUDA patch 0006: the crash report names the driver call entered last. The combined noise and echo
  model still overflows the stack inside `amdhip64_7.dll` at the same instruction; waiting for
  events on the host (patch 0004) did not change that.

## 1.1.16 (experimental)

GreenScreen's device error on the RX 9070 XT was reported at the second launch of an int8
max-pooling kernel. That kernel, compiled by ZLUDA and run on a CPU from ZLUDA's own LLVM IR with
the arguments logged on the GPU, stays inside its buffers for all 147,456 threads, and every buffer
it was given lies inside an allocation. The int8 convolution kernels launched before it do not:

* ZLUDA reads the fourth operand of `cp.async` (src-size, or ignore-src) only when it is a number.
  NVIDIA's convolution kernels pass a register, 0 for taps outside the image, together with a source
  address outside the tensor. ZLUDA dropped the operand and read the whole block from that address.
* The translator (pinned build advanced) rewrites such a `cp.async` into an ordinary copy that reads
  nothing when src-size is 0 or ignore-src holds, and otherwise reads the block and zeroes its tail,
  as ptxas's own encoding does. 171 statements in the PTX of NVIDIA's runtimes are affected; all
  rewritten modules compile for gfx1201. Not yet run on a GPU.
* FaceBoxDetection's kernels use the same statements.

## 1.1.15 (experimental)

1.1.14 regressed on the RX 9070 XT: no NVIDIA model loaded (0 of 5 checks; 1.1.13 had 2). Kernel
launches during the models' load returned `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`.

* ZLUDA patch 0004 waited on the host for every event passed to `cuStreamWaitEvent` unless the
  waiting stream was being captured. TensorRT also makes ordinary streams wait for events it
  recorded on a stream that is being captured; waiting for one of those invalidates the capture, and
  after the capture it completes only when the graph runs. The patch now remembers which events were
  last recorded during a capture and leaves those to HIP.
* The hardware test's combined stage closed a video engine the pipeline had already let go of
  (`'NoneType' object has no attribute 'close'`).

## 1.1.14 (experimental)

From 1.1.13 on the RX 9070 XT. The crash report added there answered the question about the combined
noise and echo model: exception 0xC00000FD (stack overflow) at `amdhip64_7.dll+0x3193e6`, with
`amdhip64_7.dll+0x3193eb` 43 times at the top of the stack, on the loading thread (128 MiB of stack),
after the model's last launch on a stream that had just been made to wait for two events of other
streams. The 1.1.7 report of a stack overflow in NVIDIA's code was this, seen from Python.

* ZLUDA patch 0004 (`compat/zluda-patches`): `cuStreamWaitEvent` waits for the event on the host and
  records no dependency between streams in HIP; a stream being captured keeps HIP's dependency.
* GreenScreen: with the whole device waited for after every launch, the error still arrives at the
  second launch of the int8 max-pooling kernel (1152 blocks), whose logged arguments keep it inside
  its buffers. Open.
* FaceBoxDetection: unchanged in that run. It uses the same kind of cross-stream waits, so this
  release may change it.

## 1.1.13 (experimental)

From 1.1.12 on the RX 9070 XT, with each kernel's arguments in the log:

* GreenScreen's max-pooling kernel, launched with the arguments logged for its failing launch (16
  channel groups, 72 × 128 outputs from 144 × 256 inputs, a 2 × 2 window), reads and writes inside
  its buffers on paper. The error reported at its launch is therefore likely to come from one of the
  int8 convolution kernels launched before it, arriving after their stream had been waited for; the
  same was seen in 1.1.10, where an error surfaced at a copy after a successful wait.
* The combined noise and echo model completes one pass of its 80 kernel launches and dies in the
  second, without a line from the worker's fault handler.
* No kernel that the translator refuses is looked up by NVIDIA's runtimes in these runs.

Changes, all in the diagnostic mode (**Record every CUDA call**):

* ZLUDA patch 0003: an access violation or stack overflow anywhere in the worker writes a `crash`
  line with the exception, the address it concerned, and the module and offset of the faulting
  instruction and of the return addresses on the stack. The exception is not handled.
* After each launch the device is waited for as well as the launch's stream.

## 1.1.12 (experimental)

From 1.1.11 on the RX 9070 XT, with every launch named and waited for: noise removal and room echo
removal ran again, 98 of 103 translator kernel runs gave the expected results (nine of nine with
shared memory in global memory), and the three failures now have names.

* GreenScreen: `sm72_xmma_pooling_IMMA_NCxHW32_generic_kMAX_execute_kernel_trt` ran with a grid of
  2304 blocks and failed with one of 1152 (HIP error 719); everything after it fails because the
  device is in an error state.
* FaceBoxDetection: the last launch before the worker stopped answering is
  `sm50_xmma_fprop_conv3d_c1_k1_…`.
* The combined noise and echo model: the worker's access violation follows the launch of
  `__myl_NegExpAddDiv_…`, a kernel translated from machine code.

The pooling kernel's PTX compiles to IR that matches it statement for statement, so its arguments
are needed next.

* ZLUDA patch 0003: with `ZLUDA_CHECK_LAUNCHES=1` the first launch of each kernel with a given grid
  and block also logs the first bytes of its arguments, read in a way that cannot fault.
* Replace: a background the user added can be removed from the list from its right-click menu. The
  file is not deleted, and built-in backgrounds cannot be removed.

## 1.1.11 (experimental)

From 1.1.10 on the RX 9070 XT: NVIDIA's noise removal ran for the first time (SI-SDR 5.0 to 12.1 dB
against the clean speech, pause floor −32.4 to −70.4 dBFS), room echo removal ran, and 97 of the
translator's 103 kernel runs gave the expected results, including all nine with shared memory in
global memory. Still failing: GreenScreen (`CUDA_ERROR_LAUNCH_FAILED` while preparing its first
81,920-byte kernel, HIP error 719 from the copy that writes the variant's configuration, which
points to a fault in a kernel launched before it), FaceBoxDetection (no answer in 900 s) and the
combined noise and echo model (access violation in the worker).

* ZLUDA patch 0003: with `ZLUDA_CHECK_LAUNCHES=1` every kernel launch writes a `launching` line to
  the translator's log before it starts (kernel, grid, block, shared memory, whether its variant is
  used) and is waited for; a device error is logged as `launch_fault` with the same details and
  returned from that launch. Launches into a stream that is being captured are logged, not waited for.
* The hardware test sets it when **Record every CUDA call** is ticked. Nothing changes otherwise.

## 1.1.10 (experimental)

From 1.1.9 on the RX 9070 XT: shared-memory sizes of 71,680 to 81,920 bytes were accepted and
kernels were launched with them, so the variants are found and used. NVIDIA's noise removal still
failed to load, with `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` from the first such launch.

* TensorRT launches its kernels into a stream that is being captured into a CUDA graph. ZLUDA patch
  0003 waited for the device before changing a variant's buffer, which is an error inside a capture.
  It no longer waits there. The stride and block count only grow and a replaced buffer is kept until
  the module is unloaded, so a launch replayed from a graph still finds its slices.
* 1.1.9 was built with an earlier draft of patch 0003: no `shared_in_global_launch` log line and no
  `ZLUDA_SHARED_MEMORY_LIMIT`. Its hardware test therefore reported all nine kernels as
  `VARIANT_NOT_USED`, whatever happened. `tests/test_hw_workflow.py` now checks the patch has what
  the hardware test relies on.
* A failing step (waiting, allocating, writing the configuration) is logged with HIP's error
  (`shared_in_global_error`).
* Still open from that run: a launch failure in Video Effects after the first 81,920-byte kernel,
  face detection not answering, and the crash in the combined audio model. This build's log lines
  and the nine known-answer kernels are what will separate a fault in the variants from one elsewhere.

## 1.1.9 (experimental)

From 1.1.8 on the RX 9070 XT: 88 of the translator's 94 kernels gave the expected results, and
NVIDIA's room echo removal and green screen ran. Noise removal, video denoising and face detection
did not load, and the recording of CUDA calls shows why:
`cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES)` with 71,680, 81,920 and 73,728
bytes returned `CUDA_ERROR_INVALID_VALUE`. TensorRT's convolution kernels are sized for the 100 KiB
of shared memory a block has on NVIDIA's Ampere; a block has 64 KiB on AMD's GPUs. The combined noise
and echo model launched such a kernel anyway and crashed.

* The translator (pinned build advanced) gives every kernel that uses shared memory a second form,
  `<kernel>__gshared`, with the block's shared memory in a slice of a buffer in global memory. For
  NVIDIA's own PTX, which is what these kernels arrive as, shared addresses stay offsets, `cp.async`
  becomes an ordinary copy and `ldmatrix` is spelt out. Its interpreter checks the second form
  against NVIDIA's PTX bit for bit on every kernel of its corpus that uses shared memory.
* ZLUDA patch 0003 (`compat/zluda-patches`): the load-time hook asks for those forms; a
  shared-memory size above the device's is accepted for kernels that have one; a launch whose shared
  memory does not fit uses it, with one slice per block. Launches that fit, and NVIDIA GPUs, are not
  affected.
* The hardware test runs each of the translator's kernels that use shared memory once more in the
  second form (`name@gshared`), and counts one as right only if ZLUDA's log shows that form was
  launched. The export's translator log shows which of NVIDIA's kernels were launched that way
  (`shared_in_global_launch`), or why one could not be (`shared_in_global_unusable`).
* All 75 kernels that use shared memory in the PTX NVIDIA's Audio Effects loads get the second form,
  and every one compiles for gfx1201. None of this has run on a GPU: the next hardware run is the
  test.

## 1.1.8 (experimental)

From 1.1.7 on the RX 9070 XT: the crash while loading NVIDIA's combined noise and echo model is a
stack overflow inside NVIDIA's load call, on a thread with the executable's 1.9 MiB stack.

* The threads that call NVIDIA's runtimes get a 128 MiB stack (reserved, committed as used). Whether
  the recursion is deep or endless is not known yet; if it is endless the crash remains and the
  recording of CUDA calls shows where.
* NVIDIA's own Audio Effects log goes to the worker's log unbuffered, at every level. As a file it
  was empty after the crash.
* A crash is reported by its cause and what was loading ("stack overflow in NVIDIA's code while
  loading afx noise_and_echo_removal"), not by the last lines of the crash dump.
* The hardware test no longer continues a run made by another version: after the upgrade, Start
  skipped every stage as "done in an earlier run" and re-made the 1.1.6 report. Earlier results are
  kept aside (`latest-<version>`).
* The export's trace summary also finds a trace in ZLUDA's default folder.

## 1.1.7 (experimental)

From the first run on an AMD GPU (RX 9070 XT, 1.1.6). There, the NVIDIA worker started under ZLUDA
and the translator translated every module NVIDIA's Audio Effects loaded (106 loads, 75 distinct
modules, repeats from its cache), but `NvAFX_Load` then reported `FAILED` and loading the combined
noise and echo model crashed the worker (the app stayed up and said so per effect). Video Effects
and AR never reached the worker. This release fixes what that run showed and records what is
needed to find out why the load fails.

### Fixes

* Choosing an NVIDIA mode now starts the NVIDIA worker before the video effects pick their engine.
  Before, the video engine was chosen first, so NVIDIA's Video Effects and AR were loaded in the
  application itself, without ZLUDA, and NVIDIA refused (NvCV status -19).
* On a GPU that is not NVIDIA's, NVIDIA's runtimes are never loaded in the application's own process:
  they run only in the worker, under ZLUDA. If the worker is not running, each effect says so.
* A failed NVIDIA call is not repeated on every frame: each effect logs it once and uses the open
  model until NVIDIA's engine is reloaded (worker restart or settings change); the same for a failed
  chain of video effects. Before, auto frame logged its failure about twenty times a second.

### Diagnostics

* The worker's log (`nvidia-worker.log`) now names each model it loads, how long that took, and why
  it failed, with the stack; a crash in NVIDIA's code (an access violation) leaves every thread's
  stack in it; a failing call is logged once.
* NVIDIA's own Audio Effects log is turned on in the worker (`NvAFX_InitializeLogger`): it goes to the
  worker's log or `nvafx.log`, depending on the runtime's version.
* The app log records what the worker's CUDA driver reports (device, memory, compute capability).
* Hardware test: **Record every CUDA call** runs the test's worker under ZLUDA's tracer. The export
  adds a summary of the trace (call counts, every line reporting an error, the last calls before a
  stop); the GPU modules in the trace are NVIDIA's code and are counted, never exported.
* The export includes `nvafx.log`.

### The hardware test, after the first run on an RX 9070 XT

* Its first run showed the GPU path working and **NVIDIA's dereverb model (dereverb_48k) running on
  the AMD GPU**: against the same input, about 17.5 dB less reverberation in speech pauses and 1 dB
  higher SI-SDR. The translator's test kernels gave 83 of 94 expected results.
* Each NVIDIA model check now runs in a worker of its own. In that run the combined noise and echo
  model crashed its worker, and every check after it (Video Effects, AR) failed with the same crash
  instead of running.
* Audio scores align the input with the clean speech as they align the output, so the improvement
  compares like with like. The first run reported +37 dB for the dereverb model because the
  reverberant input was scored unaligned; the real improvement was about 1 dB in SI-SDR.

### Translator: NvidiaTranslator 6f69be5 (pinned; its gates passed)

* The translator's test kernels are checked after one launch, not after the 201 launches of the
  timing loop: three of the 11 kernels reported wrong were atomics showing exactly 201 times the
  expected result.
* Two translation defects the run found, which the translator's own validation could not see:
  NVIDIA's generic atomics (`ATOM`, `RED`) were translated as global ones, so an atomic on a
  shared-memory pointer hung the GPU; and a compare-and-swap's 64-bit address was cut to 32 bits.
  Both are fixed, and its interpreter now lays memory out as a GPU does (global memory above 4 GiB,
  apart from shared memory), so validation fails without either fix. Its gates: 225 tests, 60/60
  validated, 41/41 regressions, 400 fuzzed kernels without a mismatch, 90/90 compiled for gfx1201;
  its test corpus changed only in the lifted code of four atomic kernels (no expected output).

## 1.1.6 (experimental)

### NVIDIA's Audio Effects from OpenBroadcast's own release, no account or key

* The setup gets Audio Effects on any GPU from OpenBroadcast's own package of NVIDIA's public
  1.6.1.2 runtime, on its own release (`runtime-afx-1.6.1.2-ampere-r1`). No NVIDIA account, NGC key,
  installer or administrator rights. It downloads the package over HTTPS (resumable, cut off at its
  pinned size, no redirect away from HTTPS), checks its pinned SHA-256, shows NVIDIA's licence from
  it, and unpacks every library, model and licence document against NVIDIA's own per-file pins into
  a staging folder before moving it into place. The package is deleted afterwards. The route does not
  depend on the GPU or on how NVIDIA's code runs on it.
* The package holds NVIDIA's files unmodified, NVIDIA's licence and notices, and a NOTICE.
  `scripts/runtime_package.py` makes it from NVIDIA's pinned installer, reproducibly (the same bytes
  on any system), refuses any file that is not NVIDIA's pinned file, checks a package against the
  pin, and publishes it. The Runtime package workflow does the same from NVIDIA's download in CI and
  publishes only when asked. The Release workflow refuses to ship an app whose pinned package is not
  published.
* If the package cannot be downloaded, the setup says why and asks: NVIDIA's NGC catalog with the
  user's own key, NVIDIA's installer on an RTX GPU, or leave Audio Effects out. It never chooses for
  the user, and NGC is no longer part of the default setup.
* The package is published: 1,089,745,092 bytes, SHA-256
  `51b0f6c52883392abda49f9b53b9dfde638b30d8d6d58c711bbe66c866011f32`, made in CI from NVIDIA's
  installer downloaded from NVIDIA. The Runtime package workflow then sets it up from the public
  release on fresh Windows and Linux machines (`tests/test_hosted_live.py`): interrupted and resumed,
  every file checked, GitHub the only host contacted, no credential sent, no process started; on
  Linux without root.
* `OpenBroadcastCLI.exe --setup-runtime afx` does the same without the window: it shows NVIDIA's
  licence, sets Audio Effects up only once the user types `accept`, and records the folder for the
  app. The installer test uses it on a clean Windows machine as a standard user, with NVIDIA's NGC
  and account services unreachable, and checks that the installed app then uses the runtime.

### Upgrades

* The installer test now also upgrades from 1.1.5 (and 1.0.0), each earlier installer checked
  against its published SHA-256. Every NVIDIA build 1.1.5 pinned is still pinned with the same files,
  so a runtime it set up (from NVIDIA's packages, NGC or an installer) keeps working and is not
  downloaded again; a test holds that for later releases too.
* `--selftest` reports the NVIDIA runtime folders the app uses (from the setup's choice, not only
  from environment variables).

## 1.1.5 (experimental)

### NVIDIA's Audio Effects on any GPU, from NVIDIA's NGC catalog

* NVIDIA distributes its Audio Effects runtime through NGC as a ZIP and model files, with no
  installer and no GPU check. The setup now gets it from there: it asks once for the user's NGC API
  key (sent only to `api.ngc.nvidia.com`, never saved), downloads NVIDIA's 1.6.1.7 package and the
  denoiser, dereverb and dereverb+denoiser models, shows the licence the package carries, and
  unpacks only the runtime into the user's folder, every file against its pinned SHA-256. No
  installer, no administrator rights; the package is deleted afterwards.
* 1.6.1.7 is NGC's build of the same release as the pinned 1.6.1.2 installer build. Its CUDA and
  TensorRT libraries and its models are byte-identical; only `NVAudioEffects.dll` differs, with the
  same API, the same SASS-only GPU module, and new kernels shipped as PTX. Under the mock driver its
  three effects loaded and ran; every module they used compiled for gfx1201, the SASS-only ones
  through the pinned translator (offline evidence, not GPU validation).
* One licence acceptance covers Video Effects, AR and Audio Effects: they carry the same agreement.
* Studio Voice is not set up: NGC requires NVIDIA AI Enterprise for its models.
* The setup self-test checks that NVIDIA's licence PDF can be shown (Qt's PDF viewer is bundled).

## 1.1.4 (experimental)

### NVIDIA's Video Effects and AR without installers or administrator rights

* The setup no longer runs NVIDIA's Video Effects and AR installers. It downloads NVIDIA's pinned
  packages and shows the licence they carry (the text NVIDIA's installer shows, taken from the
  package and checked against its pinned SHA-256). Once the user accepts, it reads only the
  runtime's libraries, models and licence documents out of the package into the user's own
  OpenBroadcast folder: each file at its recorded place, with its size bounded and its SHA-256
  checked, so a changed package or a decompression bomb is refused. No administrator prompt,
  nothing in Program Files or the registry, and the packages are deleted afterwards. The two
  packages carry the same licence, so it is accepted once; declining sets nothing up.
* No 7-Zip or other unpacker is involved: where each file is in NVIDIA's pinned packages is
  recorded by `scripts/nvidia_manifest.py` in `nvidia_runtimes.json`.
* Audio Effects is unchanged: on an NVIDIA RTX GPU its installer runs as NVIDIA ships it; on any
  other GPU it is not offered, because it checks the GPU.

### Security review fixes

* Searching for NVIDIA's runtimes on USB drives, drive roots and in the user's folders no longer
  follows symbolic links: a link there can point at a network share, and following it would connect
  to that share as the user. A pinned file that is a link is never opened and counts as changed.
* Copying a runtime into the user's folder stops at each file's pinned size, and licence documents
  are copied only when small and not links, so another user's folder cannot fill the user's drive.
* The quick summary on the setup's first page no longer searches the user's folders and USB drives
  (the full search runs in the background on the Components page).
* The microphone test stops playing the microphone when it is closed with Esc.
* After **Stop**, the setup's check of what was installed is no longer cancelled by that Stop.

### Licensing

* `docs/licensing.md` now states which licence each pinned runtime ships with: NVIDIA's Software
  License Agreement (v. June 5, 2024) with the Product-Specific Terms for NVIDIA AI Products
  (v. June 13, 2024), for all three. It compares them with NVIDIA's April 2021 Maxine SDK licence,
  and keeps redistribution, hardware restrictions and technical access controls apart.
  Redistribution is conditionally permitted (in Compatible Applications, with requirements), not
  prohibited outright as the document said before. OpenBroadcast still ships none of NVIDIA's files,
  because it does not meet those conditions.

## 1.1.3 (experimental)

### NVIDIA's Video Effects and AR set up with nothing to press

* The setup's Components page starts by itself once it has checked what is on the computer:
  NVIDIA's Video Effects and AR installers (and Audio Effects on an NVIDIA RTX GPU) are downloaded
  from NVIDIA first and each opens as soon as it has downloaded, while nvdisasm and AMD's HIP runtime
  download alongside. The user's part is NVIDIA's licence and Windows' permission prompt in each
  installer; what they install is then found, checked file by file and used. Before, the page waited
  for **Set up automatically** and NVIDIA's installers opened only after the 3.2 GB HIP download.
* The Engine mode page says what the next page will download and what NVIDIA's licence says,
  before anything is downloaded. **Stop** pauses the setup (downloads resume); a declined Windows
  prompt is said plainly, and one press opens the installer again.
* After an update, a setup finished by 1.1.2 or older in an NVIDIA mode without NVIDIA's Video
  Effects or AR runtime opens once more by itself (1.1.0 and 1.1.1 could not check any runtime).
* NVIDIA's libraries import Microsoft's C++ runtime (`msvcp140.dll`); the app's own redistributable
  copy is loaded for them when Windows has none. The Windows build checks that it is bundled.
* Audio Effects on an AMD GPU: a copy brought over from a PC with an NVIDIA RTX GPU is also found on
  a USB drive or at the root of a drive, with nothing to choose. NVIDIA documents no way to install
  the pinned 1.6.1.2 runtime without an NVIDIA RTX GPU; `docs/nvidia-runtimes.md` records what was
  checked (NVIDIA's documentation, its installer framework, NGC and the licence texts).

## 1.1.2 (built, not published: its changes were released in 1.1.3)

### NVIDIA only mode is strict everywhere

* No OpenBroadcast model runs in NVIDIA only mode, whatever fails. OpenBroadcast's segmentation,
  face detection and face landmarks refuse to run in it, whichever path asks for them: before, a
  failing NVIDIA GreenScreen call quietly brought in OpenBroadcast's segmentation. Frame generation
  (which has no NVIDIA runtime) does not run, and says so; the Files page, which uses OpenBroadcast's
  models only, refuses jobs and says why.
* If the list of NVIDIA's builds is missing from the installation, the setup says so and asks for a
  reinstall instead of failing.
* Regression tests: every open-model entry point is a trap in NVIDIA only mode, with the worker
  failing to start, NVIDIA's runtime failing every call, and the build list missing.

### Which engine runs, in plain view

* Every effect card on the Live page shows a badge: **NVIDIA**, **OPEN MODEL** (with why NVIDIA's is
  not running when it was chosen), **NOT RUNNING** (NVIDIA only mode, with the reason) or **OFF**.
* The Live page and the navigation bar show the NVIDIA engine's state: running (with ZLUDA and the
  GPU), starting, failed (with the reason) or off.

### Fixes

* The installed app now carries `nvidia_runtimes.json`, the SHA-256 list of NVIDIA's pinned runtime
  builds. 1.1.0 and 1.1.1 left it out of the build, so the setup could not check NVIDIA's runtimes
  and the hardware test's environment stage failed. A test now checks that every data file of the
  package is in the build, and the Windows build's self-test reads the list.
* The hardware test no longer opens empty console windows for the translator and the GPU counters.
* The Live page's panel keeps its width with long device names (a long speaker or microphone name
  cut off its right side, including the effect toggles).

### New

* Microphone test: **Listen** plays your microphone live through your speakers or headphones, with or
  without effects (the Effects switch), next to recording and playing back a sample.

## 1.1.1 (experimental)

### Security

* NVIDIA's runtime DLLs are now loaded only from folders no other user of the computer can change:
  Program Files, or the user's own OpenBroadcast folder. Before, the setup could save a runtime folder
  it found at the root of a drive (`C:\maxine\...`), which every local user may create and change,
  so another user of the same PC could have planted a DLL that the NVIDIA worker would then load.
  A proven runtime found anywhere else is now copied into the user's folder, file by file from
  NVIDIA's pinned list and hashed again while it is copied, and the copy is used; extra files in the
  original folder are never copied. A folder already saved elsewhere is not used until the setup has
  checked and copied it, and the effect says so.
* A runtime folder is resolved (junctions and links followed) before it is checked, and the
  resolved folder is what is saved, passed to the worker and loaded, so a link in a folder other
  users can change cannot be re-pointed between the check and the load. The worker itself refuses
  any folder that is not protected.
* Windows tools (PowerShell, typeperf) are started by their full System32 path.
* A runtime that is not one of the pinned NVIDIA builds is no longer used, even with NVIDIA's
  signature on its main library: the libraries beside it cannot be checked.
* Settings › Effects engine no longer sets runtime folders directly; its buttons open the setup,
  which checks and copies them.

## 1.1.0 (experimental)

OpenBroadcast now carries and manages the compatibility layer for NVIDIA's runtimes on AMD GPUs,
instead of leaving it to developer scripts. The NVIDIA path is experimental: it has not yet run on
an AMD GPU, and the in-app hardware test is how it gets validated.

### NVIDIA engine

* **Bundled compatibility layer:** the installer carries the patched ZLUDA and the SASS translator as
  an executable (NvidiaTranslator's own CI build at commit 66c73eb, which passed its validation
  gates; OpenBroadcast keeps no copy of the translator's source). No
  Python, Git, Rust or terminal is needed to use it.
* **NVIDIA worker process:** NVIDIA's runtimes run in a separate process, under ZLUDA on AMD GPUs,
  configured by the app (translator hook, translation cache, nvdisasm, HIP runtime). A crash or hang
  ends the worker, not the app; it restarts with backoff. Audio and video travel through shared
  memory.
* **Modes:** NVIDIA preferred, NVIDIA only (strict: never an open model, failures shown with their
  reason) and open models only, chosen in the setup and in Settings. Profiles from 1.0 that chose
  NVIDIA's engine keep NVIDIA first; others are asked.
* **First-launch setup:** detects the GPU and driver; finds NVIDIA's runtimes (NVIDIA's install
  folders and registry entries, test layouts, Downloads/Desktop/Documents) and proves every library
  and model against NVIDIA's pinned builds by SHA-256; then, with one button, downloads AMD's HIP
  runtime and nvdisasm (pinned by SHA-256) and NVIDIA's own installers for missing runtimes, which
  it opens so the user accepts NVIDIA's licence there; and checks the engine. NVIDIA's Audio Effects
  installer refuses non-RTX GPUs and is not worked around. What cannot be automated, and why, is in
  docs/licensing.md.
* **In-app hardware test** (Settings › Effects engine): GPU and CUDA driver, the translator's test
  kernels on the GPU, each NVIDIA model (audio scored against a clean reference), the app's
  pipelines in NVIDIA only mode, GPU load and memory, resumable, with a redacted export.
* **More of NVIDIA's models:** noise and echo removal together use NVIDIA's combined
  dereverb+denoiser model; video super resolution uses NVIDIA SuperRes; consecutive NVIDIA video
  effects run as one GPU pass (one upload, one download, one worker call per frame).
* **Translation cache:** translated GPU modules are kept per user and reused, keyed by the module,
  the translator's version and source, nvdisasm's hash and the target.

### Translator (NvidiaTranslator, pinned)

* Corrupted GPU modules are refused instead of crashing the translator; nvdisasm runs with time,
  memory and output limits (a corrupted 5 KB module made it allocate 13 GB); fatbinary
  decompression is bounded.
* PTX output is byte-identical on Windows (it used to get CRLF line endings).
* Baseline and validation gates recorded; every gate passes at the pinned revision.

### Changed

* The agent gateway is off until enabled in Settings.
* Robust Video Matting (GPL-3.0) is no longer bundled or downloaded automatically.

## 1.0.0 follow-up fixes (included in 1.1.0)

### Security

An independent review of the code found nothing malicious (no telemetry, uploads, credential
access, obfuscation or hidden behaviour) and these problems, all fixed:

* **Virtual camera:** 1.0.0 could register it from a per-user install, a folder any program running
  as you could change, yet Windows loads it into every program that lists cameras. It is now only
  registered from Program Files (an all-users install). The installer also looked for it in the wrong
  folder, so it was never offered. If you registered it from a 1.0.0 per-user install, unregister it
  once from an administrator prompt:
  `regsvr32 /u "%LOCALAPPDATA%\Programs\OpenBroadcast\_internal\vcam\UnityCaptureFilter64.dll"`.
* **Agent gateway:** web pages on other local ports could call it; now only requests without a
  browser origin or from the gateway's own origin are accepted. File jobs refuse network (UNC) and
  relative paths, which could make Windows send your credentials to a host the caller chose, and an
  explicit output path must have a media extension. The key light ignores network environment paths.
* **Models:** a cached model is now used only if it matches its pinned SHA-256, not just its size.
* **Hardware test:** supplied NVIDIA installers and runtime folders left by earlier runs are checked
  against the pins again; the harness download must come with its published hash; the results archive
  also redacts the 8.3 form of your home folder and the path of your `--input` photo.
* **CI:** every workflow runs with a read-only token except the release's publish step; checkouts
  do not store the token; workflow inputs reach shell commands only through environment variables.
* **Agent gateway** is now off until you turn it on in Settings (1.0.0 started it by default).
* **Robust Video Matting** (GPL-3.0) is no longer bundled or downloaded automatically, as the docs
  already said; Settings › AI models downloads it on request. File jobs no longer fetch it.
* "Launch when I sign in" is no longer ticked by default; the screenshot script uses a throwaway
  profile; the corpus exporter refuses to delete a folder it did not create.

### Supply chain

* Every download is pinned. The Windows build and the hardware test's bootstrap install exact
  package versions with wheel hashes (`locks/`, `pip --require-hashes`); GitHub Actions are pinned
  to commit SHAs; Inno Setup and PyInstaller to fixed versions.
* NVIDIA's runtime installers, its AFX sample and the TensorRT wheel are checked against SHA-256
  pins (`compat/pins.py`), downloaded or supplied; a mismatching file is deleted and the run stops.
* Unity Capture's filter is taken from a fixed commit with checked DLL hashes, and its MIT notice now
  ships in `vcam\LICENSE.txt` (1.0.0's build copied no licence file for it).
* The comparison run against unpatched upstream ZLUDA is opt-in (`--compare-upstream-zluda TAG`),
  pinned by tag and checked against GitHub's recorded digest.
* The AI models' provenance is listed in `THIRD_PARTY_NOTICES.md`; all were inspected (standard
  ONNX operators only, no external data, no embedded functions).

## 1.0.0

The first release: OpenBroadcast's open-model effects (noise and echo removal, background
blur, removal and replacement, auto frame, eye contact, video noise removal, super resolution and
the rest, see [docs/FEATURE_PARITY.md](docs/FEATURE_PARITY.md)), virtual microphone, speaker and
camera output, and the agent API; and the following.

### NVIDIA's original models (experimental)

OpenBroadcast can run NVIDIA's own Maxine models in place of its open ones (Settings › AI
processing). On an NVIDIA GPU this works directly; on an AMD GPU it goes through ZLUDA and this
project's SASS-to-PTX translator, which has been checked offline but **not yet run on AMD
hardware** (see [docs/nvidia-runtime-parity.md](docs/nvidia-runtime-parity.md)).

* Audio: noise removal, room echo removal and both together, on the microphone and speaker routes.
* Video: GreenScreen matte for background removal, replacement and blur, NVIDIA's BackgroundBlur,
  NVIDIA's GPU compositing for replacement and removal, and video noise removal.
* AR: face boxes for auto frame and gaze redirection for eye contact.
* Every effect's card says which engine processed it, and so does the status API (`engines`, per
  effect: engine, detail and, when NVIDIA's was chosen but OpenBroadcast's ran, the reason).
  Effects with no public NVIDIA model, a runtime that does not load, and an NVIDIA call that fails
  mid-stream (after which OpenBroadcast's model takes over that effect) all show as OpenBroadcast's,
  in the warning colour. The Files page says files always use OpenBroadcast's models.
* `python compat\run_app_with_zluda.py --dir C:\maxine` starts the app through the patched ZLUDA
  with the translator and the runtime folders the hardware test downloaded.

### Hardware test for AMD GPUs

`python compat\amd_validation.py --dir C:\maxine --input <photo>` runs the translator corpus on the
GPU, NVIDIA's audio effects, every Video Effects and AR configuration, NVIDIA's compositing, and
the effects together as Broadcast stacks them, then writes a report and a results zip.

* The report keeps three layers apart: the translator alone, NVIDIA's runtimes, and the app
  driving them.
* It uses the patched ZLUDA that CI builds and attaches to the release (verified by SHA-256 and
  against the checkout's patch hashes) and only builds it locally if there is none.
* Resumable: finished parts are skipped on the next run; `--rerun a|b|c` and `--video-only` repeat
  single parts or video configurations, merged into the earlier results.
* GPU memory and engine utilisation are sampled during each part (Windows performance counters).
* The results zip has the user name, computer name and home folder redacted, and no binaries,
  models or images.

### Translator

* A conversion fuzz family and double-precision support (division, min/max) found and fixed eight
  translation defects, including `CS2R` zeroing only half a register pair, which affected 84 of the
  305 kernels NVIDIA's runtimes use.
* The interpreter now poisons unwritten registers; `regcheck.py` and `width_audit.py` look for lost
  register writes.
* ZLUDA patch 0001 implements the seven CUDA driver functions NVIDIA's runtimes call that upstream
  lacked.

### Packaging

* The packaged app includes every module, and `--selftest` reports the NVIDIA engine.
* The installer installs for the current user without administrator rights; the virtual camera is
  offered for all-users installs, or later from Settings.
* The Windows build carries `THIRD_PARTY_NOTICES.md` and each bundled package's licence files.
* The ZLUDA build pins Rust 1.97.0 (newer Cargo's build-directory layout breaks ZLUDA's
  `llvm_zluda` build script) and no longer fails at its very end.

