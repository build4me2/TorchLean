/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import TorchLean.NN.Batch
public import TorchLean.NN.Ops
public import TorchLean.NN.Session.Apply

/-!
# Eager Operations

Run an `Ops` program on the tape of an eager session. The instance lives here so evaluation and
recording can use it without importing trainer construction.
-/

@[expose] public section

namespace TorchLean

open TorchLean.Tensor

/--
Monad used for the eager `Ops` instance: read an `Session α` and execute in `IO`.

An `Ops` program in this monad runs each operation as it is called, on the session's mutable tape.
-/
abbrev SessionM (α : Type) [Storage α] :=
  ReaderT (Session α) IO

/--
`Ops` instance for the eager Torch-style runtime. Each operator is recorded at once on the hidden
mutable tape of the `Session` it reads: `detach` by `Session.detach`, every other
operator by `Session.apply` under its selected capsule, whose outputs it returns.

`updateBuffers?` reads each parameter it names as the parameter's own current value, not the
recorded leaf, which under mixed precision is the compute-format copy: a stale host copy
synchronized first (`Param.syncToHost`). A value that is not a parameter is the recorded one. It
writes the updated values back to the state tensors whose role is a buffer (`StateRole.buffer`),
never to a trainable or frozen parameter, or, while the session has a sink
(`Session.State.bufferSink`), hands the update to the sink as a `Session.BufferUpdate` and writes
nothing. With a sink the forward reads only the values that are not parameters, which a reset of
the tape drops; a parameter is read when the sink runs the update, and only if the sink's `read`
gives no value for it, so a parameter whose value comes from a provider is not fetched again for an
update whose sink supplies it.
-/
instance instOpsSessionM {α : Type} [Storage α] [Context α] [TensorTransfer α] :
    Ops (SessionM α) α where
  Ref := fun s => TensorRef α s
  DataRef := fun β _ s => Tensor β s
  dataConst := fun x => x
  mapData := fun f x => f x
  observe := fun x session => do return (← session.getValue x).item
  updateBuffers? := some fun roles refs input update session => do
    let parameters ← session.paramsByLeaf.get
    -- How each value the update starts from is read. A parameter's current value whatever the
    -- host cache holds, a stale host copy synchronized first; reading the recorded leaf instead
    -- gave under mixed precision the compute-format copy, so what a step computed depended on
    -- whether the parameters had been read back. A value that is not a parameter is read now, as
    -- recorded.
    let rec readersOf : {ss : List Shape} → Pack (TensorRef α) ss →
        IO (Pack (fun s => IO (Tensor α s)) ss)
      | [], .nil => pure .nil
      | shape :: _, .cons ref rest => do
          session.validateTensorRef ref
          let reader : IO (Tensor α shape) ← match parameters[ref.id]? with
            | some parameter => pure do
                Param.syncToHost parameter.param
                let value ← parameter.get
                if h : value.shape = shape then pure (value.cast h)
                else throw <| IO.userError "buffer update: state shape mismatch"
            | none => do
                let value ← session.getValue ref
                pure (pure value)
          pure (.cons reader (← readersOf rest))
    let rec readAll : {ss : List Shape} → Pack (fun s => IO (Tensor α s)) ss → IO (TensorPack α ss)
      | [], .nil => pure .nil
      | _ :: _, .cons reader rest => do pure (.cons (← reader) (← readAll rest))
    -- Before anything is read or written: inside a replay region the update does not run.
    session.noteBufferUpdate
    let readers ← readersOf refs
    let x ← session.getValue input
    -- Hand `put` each new value of a buffer, with its position.
    let rec write : {ss : List Shape} → StateRoles ss → Pack (TensorRef α) ss → TensorPack α ss →
        Nat → (Nat → SomeParam α → SomeTensor α → IO Unit) → IO Unit
      | [], .nil, .nil, .nil, _, _ => pure ()
      | _ :: _, .cons role roles, .cons ref rest, .cons value values, i, put => do
          if role == .buffer then
            if let some parameter := parameters[ref.id]? then
              put i parameter (SomeTensor.ofTensor value)
          write roles rest values (i + 1) put
    match ← session.bufferSink.get with
    | none =>
      write roles refs (← update (← readAll readers) x) 0 fun _ parameter value =>
        parameter.set value
    | some sink =>
      let rec storagesOf : {ss : List Shape} → Pack (TensorRef α) ss →
          List (Option (Param.Cells α))
        | [], .nil => []
        | _ :: _, .cons ref rest => (parameters[ref.id]?.map (·.cells)) :: storagesOf rest
      -- The values the update starts from: those `lookup` gives, else those of `readers`, a
      -- parameter read only now.
      let rec reread : {ss : List Shape} → Pack (fun s => IO (Tensor α s)) ss → Nat →
          (Nat → IO (Option (SomeTensor α))) → IO (TensorPack α ss)
        | [], .nil, _, _ => pure .nil
        | shape :: _, .cons reader rest, i, lookup => do
          let value ← match ← lookup i with
            | some stored =>
              if h : stored.shape = shape then pure (stored.cast h)
              else throw <| IO.userError "buffer update: state shape mismatch"
            | none => reader
          pure (.cons value (← reread rest (i + 1) lookup))
      sink
        { storages := storagesOf refs
          run := fun lookup put => do
            write roles refs (← update (← reread readers 0 lookup) x) 0 fun i _ value =>
              put i value }
  applyAll := fun {ins outs} op [supported : Op.Supported α op] args sess =>
    match ins, outs, op, args with
    | _, _, .detach (s := s), (x, ()) => do
      letI := supported.caps
      return (← Session.detach (α := α) sess (sh := s) x
        (name := some (Op.encode ⟨_, _, Op.detach (s := s)⟩).tag), ())
    | ins, _, op, args => do
        let args ← Session.Args.ofPorts sess ins args
        letI := supported.caps
        sess.apply (Op.encode ⟨ins, _, op⟩).tag op args
  applyRandom := fun {ins _} op seed args sess => do
    let args ← Session.Args.ofPorts sess ins args
    letI : Op.Capabilities α := Op.Need.Supplied.empty.caps
    return (← sess.applyRandom (Op.encode ⟨ins, _, op.at 0⟩).tag op.at seed args).1
  atomic := fun act sess => Session.atomic sess (act sess)
  const := fun {s} t => fun sess => Session.const (α := α) sess (sh := s) t

end TorchLean
