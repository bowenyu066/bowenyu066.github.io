---
title: "Sparkie"
date: 2026-09-20
updated: 2026-12-13
excerpt: "A voice agent that takes part in Zoom meetings like a colleague, from HackMIT 2026 to our MIT 6.S978 final project."
image: "/images/projects/sparkie/film.jpg"
imageAlt: "A six-person video meeting with Sparkie in one of the tiles, listening"
showHeroImage: false
highlighted: true
highlightOrder: 1
tags:
  - AI Agent
  - Voice
  - Zoom
  - Python
links:
  - label: "Website"
    url: "https://bowenyu066.github.io/sparkie/"
  - label: "GitHub"
    url: "https://github.com/bowenyu066/sparkie"
draft: false
---

AI agents are great tools, but they still live in a separate chat window. You stop the meeting, open ChatGPT, paste in what everyone just said, wait, then copy the answer back ... and by then the conversation has moved on. **So why not let the agent join the Zoom call itself, listen like a real teammate, and get work done while we keep talking?**

That's **Sparkie**. It joins your meeting as a participant, stays quiet while people talk among themselves, and jumps in when someone turns to it, even if they never say its name. Need some research, a draft, or a bit of code? Sparkie hands it to agents working in the background, keeps chatting in the meantime, and waits for a natural pause before telling you what it found. It's open source, so you can [try it yourself](https://github.com/bowenyu066/sparkie)!

<video controls playsinline preload="none" poster="/images/projects/sparkie/film.jpg" src="https://bowenyu066.github.io/sparkie/media/sparkie-film.mp4" aria-label="A four-minute film of Sparkie in a planning meeting"></video>

Sparkie started as a weekend hack at HackMIT 2026, and we kept going with it as our final project for MIT 6.S978 (Fall 2026). The question we wanted to answer: **can careful engineering around an existing voice model (such as GPT-Realtime), without retraining it, turn it into a good meeting colleague?**

## Why meetings are hard

Voice models like GPT Realtime are built for one person talking to one assistant, so they reply the moment you stop talking. That's great in a one-on-one chat ... and pretty awkward in a meeting, where people mostly talk *to each other*. A good meeting colleague needs to do three things these models don't. It should speak only when it's addressed or actually has something worth saying. It should take on real work, and even offer help before anyone asks. And it should keep track of who said what, so that "the second option" means something, and only the right person's "yes" counts.

## How it works

![Sparkie's architecture](/images/projects/sparkie/architecture.png)

The trick is to wrap one GPT-Realtime-2.1 session in a few small parts, each in charge of a single decision. Zoom gives every speaker their own audio track, so each line of the transcript comes with a name attached. On the **fast track**, a wake check reads every new line and decides in a fraction of a second whether it's meant for Sparkie, and only then is the voice allowed to reply. Real work goes to the **slow track**, where Codex or Claude agents run in parallel while a *scout* follows the whole meeting, spots things nobody has picked up yet, and lines up remarks for later. The scout takes a few seconds per call, which is way too slow for live conversation, so it leaves behind **quick yes/no checks on every new line** that can release a remark at just the right moment, or drop it once it no longer fits.

## So, does it work?

Pretty well, actually! On the Duplex-MPE benchmark, Sparkie stayed silent when nobody was talking to it 99.7% of the time, while still answering more requests correctly than any published full-duplex speech model. Our favorite comparison: when one person asked *another* person a question and paused, the voice model on its own jumped in all 50 times. Inside Sparkie, it jumped in zero times.

![Duplex-MPE: Sparkie answers more requests correctly than published full-duplex speech models while staying silent when not addressed](/images/projects/sparkie/duplex-mpe.png)

Knowing who's speaking turned out to matter a lot. On MP-Bench, just adding speaker names took Sparkie's acceptable debate verdicts from 34% to 81%.

![MP-Bench accuracy and reply latency](/images/projects/sparkie/mp-bench.png)

The part we spent the most time engineering, long background work happening *inside* a live conversation, isn't covered by any benchmark. So we ran Sparkie through more than a dozen Zoom and simulated meetings of up to 30 minutes. It stayed out of side conversations, kept chatting while its workers researched and drafted in parallel, and restarted or cancelled tasks whenever people changed their minds. The price is speed: Sparkie replies about two seconds slower than the voice model alone.

My favorite moment came during our final presentation. With Sparkie in the meeting and its initiative turned all the way up, I asked the audience whether we could engineer around existing voice models to make them good meeting colleagues ... and Sparkie spoke up on its own to answer!

## Where it all started

![The HackMIT workflow](/images/projects/sparkie/workflow.png)

The very first version came together over one weekend at HackMIT 2026, and it already split the voice conversation from the background work. A voice agent handled the talking, Deepgram transcribed everyone into a shared workspace, a backend agent picked up any task that needed tools or files, and a fast model decided in under a second whether Sparkie should respond at all. Check out the [demo video](https://youtu.be/-kOeUK9_kIs) for a real meeting from that weekend, and the [hackathon presentation](/sparkie-hackmit/) too!

Huge shout out to my wonderful teammates: [Yeyin Zhu](https://www.linkedin.com/in/yeyin-zhu-571b072a4/) and [Zehua Wang](https://zehuaw1.github.io/) for taking Sparkie much further in 6.S978, and [Hanhong Zhao](https://hope7happiness.github.io/) and [Yifan Kang](https://yifank.github.io/) for building the first version with me at HackMIT. If you'd like to collaborate on Sparkie, feel free to reach out!

![Group photo of the HackMIT Sparkie team](/images/projects/sparkie/group-photo.jpeg)
