// Adaptive-Kalman-Filtering: Unsupervised Neural-MLE AKF Architecture & Dataflow
// Pure deterministic vector schematic (Typst 0.15.1, zero generative AI)
// Opaque fills for crisp rendering on both GitHub Light and Dark themes.

#set page(width: 196mm, height: auto, margin: 4mm, fill: white)
#set text(font: ("DejaVu Sans", "Arial"), size: 8pt, fill: rgb("#1E293B"))

#let c-blue = rgb("#1D4ED8")
#let c-blue-bg = rgb("#EFF6FF")
#let c-teal = rgb("#0F766E")
#let c-teal-bg = rgb("#E6F4F1")
#let c-emerald = rgb("#059669")
#let c-emerald-bg = rgb("#ECFDF5")
#let c-amber = rgb("#D97706")
#let c-amber-bg = rgb("#FFFBEB")
#let c-crimson = rgb("#DC2626")
#let c-crimson-bg = rgb("#FEF2F2")
#let c-orange = rgb("#C85A17")
#let c-orange-bg = rgb("#FDF2E9")
#let c-purple = rgb("#7C3AED")
#let c-purple-bg = rgb("#F5F3FF")
#let c-slate = rgb("#475569")
#let c-slate-bg = rgb("#F8FAFC")
#let c-border = rgb("#CBD5E1")

#let stage-header(txt, color) = box(width: 100%, height: 12pt)[
  #align(left + top)[#text(size: 7.4pt, weight: "bold", fill: color)[#txt]]
]

#let node(title, sub, accent: c-blue, bg: c-blue-bg, w: 100%) = box(
  width: w,
  fill: bg,
  stroke: 1.05pt + accent,
  radius: 3.5pt,
  inset: (x: 5pt, y: 4.5pt),
)[
  #align(center + horizon)[
    #text(weight: "bold", size: 8.2pt, fill: rgb("#0F172A"))[#title]
    #if sub != none [
      #linebreak()
      #text(size: 7.5pt, fill: c-slate)[#sub]
    ]
  ]
]

#let arrow-r(len: 20pt, color: c-blue, dashed: false, lbl: none) = {
  let pat = if dashed { (3pt, 2pt) } else { none }
  let shaft = box(width: len - 5pt, height: 6pt)[
    #place(horizon, line(length: len - 5pt, stroke: (paint: color, thickness: 1.2pt, dash: pat)))
  ]
  let head = box(width: 5.5pt, height: 6pt)[
    #place(horizon, polygon(fill: color, stroke: none, (0pt, 0.5pt), (5.5pt, 3pt), (0pt, 5.5pt), (1.4pt, 3pt)))
  ]
  align(center + horizon)[
    #if lbl != none [
      #text(size: 6.9pt, fill: color, weight: "bold")[#lbl]
      #v(-3pt)
    ]
    #stack(dir: ltr, spacing: 0pt, shaft, head)
  ]
}

#let arrow-l-head(color: c-purple) = box(width: 6pt, height: 6pt)[
  #place(horizon, polygon(fill: color, stroke: none, (5.5pt, 0.5pt), (0pt, 3pt), (5.5pt, 5.5pt), (4.1pt, 3pt)))
]

#let arrow-d(len: 10pt, color: c-blue, dashed: false) = {
  let pat = if dashed { (3pt, 2pt) } else { none }
  let shaft = box(width: 6pt, height: len - 4.5pt)[
    #place(center, line(angle: 90deg, length: len - 4.5pt, stroke: (paint: color, thickness: 1.1pt, dash: pat)))
  ]
  let head = box(width: 6pt, height: 5pt)[
    #place(center, polygon(fill: color, stroke: none, (0.6pt, 0pt), (3pt, 5pt), (5.4pt, 0pt), (3pt, 1.2pt)))
  ]
  stack(dir: ttb, spacing: 0pt, shaft, head)
}

#align(center)[
  #text(size: 9.8pt, weight: "bold", fill: rgb("#0F172A"))[
    Unsupervised Neural Maximum-Likelihood Adaptive Kalman Filtering (Neural-MLE AKF)
  ]
]
#v(4pt)

// Three equal-height stage cards linked by explicit horizontal dataflow arrows
#grid(
  columns: (1.02fr, 28pt, 1.32fr, 28pt, 0.98fr),
  align: horizon,
  gutter: 0pt,

  // Stage 1
  box(width: 100%, height: 188pt, fill: c-slate-bg, stroke: 0.9pt + c-border, radius: 4pt, inset: 7pt)[
    #stage-header([① Neural Covariance Actor $cal(F)_theta$], c-blue)
    #v(5pt)
    #align(center)[
      #node("Observation Input", $z_k in RR^m " (or " z_(1:T) " in M1)"$, accent: c-slate, bg: white)
      #v(3pt)
      #arrow-d(len: 10pt, color: c-blue)
      #v(3pt)
      #node("ReLU MLP Backbone", $"Linear"(d_"in", h_1) -> "Linear"(h_1, h_2)$, accent: c-blue, bg: c-blue-bg)
      #v(3pt)
      #arrow-d(len: 10pt, color: c-blue)
      #v(3pt)
      #grid(
        columns: (1fr, 1fr),
        gutter: 4pt,
        node("Head Q", $Q_k = L_Q L_Q^top$, accent: c-teal, bg: c-teal-bg),
        node("Head R", $R_k = L_R L_R^top$, accent: c-teal, bg: c-teal-bg),
      )
    ]
  ],

  // Inter-stage arrow 1 -> 2
  arrow-r(len: 24pt, color: c-teal, lbl: $Q_k, R_k$),

  // Stage 2
  box(width: 100%, height: 188pt, fill: c-slate-bg, stroke: 0.9pt + c-border, radius: 4pt, inset: 7pt)[
    #stage-header([② Differentiable Kalman Recursion], c-teal)
    #v(5pt)
    #align(center)[
      #node("Time Update (Predict)", $hat(x)_k^- = F_k hat(x)_(k-1)^+, quad P_k^- = F_k P_(k-1)^+ F_k^top + Q_k$, accent: c-teal, bg: c-teal-bg)
      #v(3pt)
      #arrow-d(len: 10pt, color: c-teal)
      #v(3pt)
      #node("Innovation & Cholesky Solve", $e_k = z_k - H_k hat(x)_k^-, quad S_k = H_k P_k^- H_k^top + R_k$, accent: c-teal, bg: white)
      #v(3pt)
      #arrow-d(len: 10pt, color: c-teal)
      #v(3pt)
      #node("Measurement Update (Std / Joseph)", $K_k = P_k^- H_k^top S_k^(-1), quad hat(x)_k^+ = hat(x)_k^- + K_k e_k$, accent: c-teal, bg: c-teal-bg)
    ]
  ],

  // Inter-stage arrow 2 -> 3
  arrow-r(len: 24pt, color: c-orange, lbl: $e_k, S_k$),

  // Stage 3
  box(width: 100%, height: 188pt, fill: c-slate-bg, stroke: 0.9pt + c-border, radius: 4pt, inset: 7pt)[
    #stage-header([③ Unsupervised NLL Loss], c-orange)
    #v(5pt)
    #align(center)[
      #node("Gaussian Innovation NLL", $ell_k = 1/2 (ln |S_k| + e_k^top S_k^(-1) e_k) + "const"$, accent: c-orange, bg: c-orange-bg)
      #v(3pt)
      #arrow-d(len: 10pt, color: c-orange)
      #v(3pt)
      #node("Window Accumulation", $cal(L)(theta) = 1/B sum_(i=1)^B sum_(k in cal(W)) ell_k^((i))$, accent: c-orange, bg: white)
      #v(3pt)
      #arrow-d(len: 10pt, color: c-purple, dashed: true)
      #v(3pt)
      #node("TBPTT Gradient Update", [$theta <- "Opt"(theta, nabla_theta cal(L))$ (no $x_k$)], accent: c-purple, bg: c-purple-bg)
    ]
  ],
)

#v(5pt)

// Backprop return bar connecting Stage 3 -> Stage 1 using crisp vector arrows
#align(center)[
  #box(width: 100%, fill: c-purple-bg, stroke: (paint: c-purple, thickness: 0.85pt, dash: (4pt, 2.5pt)), radius: 3pt, inset: (x: 8pt, y: 4pt))[
    #grid(
      columns: (auto, 1fr, auto, 1fr),
      align: horizon,
      gutter: 4pt,
      arrow-l-head(color: c-purple),
      line(length: 100%, stroke: (paint: c-purple, thickness: 0.9pt, dash: (3pt, 2pt))),
      text(size: 7.1pt, fill: c-purple, weight: "bold")[
        Unsupervised Backpropagation Through Kalman Window: $nabla_theta cal(L)$ Updates Actor $theta$ (No Ground-Truth States)
      ],
      line(length: 100%, stroke: (paint: c-purple, thickness: 0.9pt, dash: (3pt, 2pt))),
    )
  ]
]

#v(4pt)

// Bottom strip: M1–M4 modes & SPD options
#box(width: 100%, fill: white, stroke: 0.85pt + c-border, radius: 4pt, inset: (x: 7pt, y: 5pt))[
  #grid(
    columns: (1fr, 1fr, 1fr, 1fr),
    gutter: 6pt,
    node("M1 · Offline Seq", $z_(1:T) -> (Q, R) "  (1 upd/ep)"$, accent: c-purple, bg: c-purple-bg),
    node("M2 · Offline Step", $z_k -> (Q_k, R_k) "  (" w = T ")"$, accent: c-emerald, bg: c-emerald-bg),
    node("M3 · Offline Window", $z_k -> (Q_k, R_k) "  (" w < T ")"$, accent: c-amber, bg: c-amber-bg),
    node("M4 · Online Stream", $"1-pass causal  (" w = 5 ")"$, accent: c-crimson, bg: c-crimson-bg),
  )
  #v(3.5pt)
  #align(center)[
    #text(size: 7.5pt, fill: c-slate)[
      *SPD Parameterizations:* Full Cholesky ($L L^top$ with Softplus diagonal) or bounded log-diagonal ($exp(L_max tanh(u slash L_max))$).
      *Systems:* 3D chaotic Lorenz-63 ($n=m=3$) & 21-state loosely-coupled GNSS/INS ESKF ($n=21, m=3$).
    ]
  ]
]
