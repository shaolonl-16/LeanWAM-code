"""Opt-in deployment acceleration; no parameters or training state are registered."""

import threading
import torch
from leanwam.serving.image_tools import to_pil_preserve

OPTION_NAMES = ("qwen_dino_parallel", "cuda_graph", "compile_action", "compact_action_kv")


def inference_options(config):
    values = tuple((config.framework.get(name, False) for name in OPTION_NAMES))
    if any((not isinstance(value, bool) for value in values)):
        raise ValueError("FutureExtractor inference switches must be YAML booleans")
    return dict(zip(OPTION_NAMES, values))


def tree_map(fn, value):
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, dict):
        return {key: tree_map(fn, item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)((tree_map(fn, item) for item in value))
    return value


def signature(value):
    if isinstance(value, torch.Tensor):
        return (tuple(value.shape), value.dtype, value.device, tuple(value.stride()))
    if isinstance(value, dict):
        return tuple(((key, signature(item)) for key, item in value.items()))
    if isinstance(value, (tuple, list)):
        return tuple((signature(item) for item in value))
    return value


class CudaGraphCall:
    """One bounded shape slot, refreshed input buffers and no captured RNG draws."""

    def __init__(self, function, device):
        self.function, self.device = (function, device)
        self.graph, self.key = (None, None)
        self.captures = 0

    def prepare(self, inputs, extra_key=None):
        key = (signature(inputs), extra_key)
        if self.graph is not None and key == self.key:
            return
        torch.cuda.synchronize(self.device)
        self.graph = None
        self.inputs = tree_map(lambda tensor: tensor.clone(), inputs)
        stream = torch.cuda.Stream(device=self.device)
        main = torch.cuda.current_stream(self.device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.function(self.inputs)
        main.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = self.function(self.inputs)
        self.graph, self.output, self.key = (graph, output, key)
        self.captures += 1

    def __call__(self, inputs, extra_key=None):
        self.prepare(inputs, extra_key)
        stream = torch.cuda.current_stream(self.device)

        def copy(destination, source):
            if isinstance(source, torch.Tensor):
                source.record_stream(stream)
                destination.copy_(source)
            elif isinstance(source, dict):
                for key in source:
                    copy(destination[key], source[key])
            elif isinstance(source, (tuple, list)):
                for target, value in zip(destination, source):
                    copy(target, value)

        copy(self.inputs, inputs)
        self.graph.replay()
        return self.output


class CompiledActionLoop:
    """Native cached-MoT sampler with per-query invariants and compiled steps.

    Learned features are recalculated on every query. No text, world K/V, state,
    or timestep embedding is reused across observations. Inductor's automatic
    CUDA Graphs are disabled so cuda_graph remains an independent switch.
    """

    def __init__(self, head, *, compile_step=True, compact_action_kv=False):
        self.head, self.mot = (head, head.mot)
        self.compact_action_kv = compact_action_kv and set(self.mot.action_groups) == {"C", "A"}
        if "A" in self.mot.current_groups:
            raise ValueError("compile_action requires observation-only WE (A absent from WE_cur_attn_mask)")
        self.step = self._step
        if compile_step:
            self.step = torch.compile(
                self._step,
                fullgraph=True,
                dynamic=not self.compact_action_kv,
                options={"triton.cudagraphs": False},
            )

    def _step(self, actions, state_features, world_cache, mask, positions, timesteps, state_condition, steps):
        head, mot = (self.head, self.mot)
        features = head.action_encoder(actions, timesteps)
        if positions is not None:
            features = features + positions
        tokens = head._compose_dit_input(features, state_features)
        temb = head.model.timestep_encoder(timesteps)
        if state_condition is not None:
            temb = temb + state_condition.to(temb.dtype)
        for block, (prefix_k, prefix_v) in zip(head.model.transformer_blocks, world_cache):
            queries, keys, values, modulation = mot._action_attention_inputs(block, tokens, temb)
            attended = mot._attend(
                queries,
                torch.cat((prefix_k, keys), dim=1),
                torch.cat((prefix_v, values), dim=1),
                block.attn1.heads,
                mask,
            )
            tokens = mot._finish_block(block, tokens, attended, modulation)
        velocity = head.action_decoder(tokens[:, -actions.shape[1] :])
        return actions + velocity.to(actions.dtype) / steps

    def __call__(self, inputs):
        head, mot = (self.head, self.mot)
        context = mot._project_context(inputs["context"])
        reference = mot._layer_context(context, 0)
        context_mask = mot._context_mask(reference, inputs["context_mask"])
        current_mask = inputs["current_mask"]
        state = inputs["state"]
        state_features = head.state_encoder(state) if state is not None else None
        cache = mot.prepare_world_cache(context, inputs["current"], context_mask, current_mask)
        actions = inputs["noise"]
        num_action = actions.shape[1]
        if state_features is not None and (not head.adaln_state):
            num_action += state_features.shape[1]
        if head.future_tokens is not None:
            num_action += head.future_tokens.num_embeddings
        if self.compact_action_kv and set(mot.action_groups) == {"C", "A"}:
            start = 0 if mot.context_cross else reference.shape[1]
            end = start + mot.num_current_tokens
            cache = [
                (key[:, start:end].contiguous(), value[:, start:end].contiguous()) for key, value in cache
            ]
            mask = (
                None
                if current_mask is None
                else torch.cat(
                    (current_mask.bool(), current_mask.new_ones(len(reference), num_action).bool()), dim=1
                )[:, None, None]
            )
        else:
            num_world = mot.num_current_tokens + mot.num_future_queries
            mask = mot._expert_attention_mask(context_mask, num_action, current_mask)[:, :, num_world:]
        positions = (
            head.position_embedding(torch.arange(actions.shape[1], device=actions.device))[None]
            if head.config.add_pos_embed
            else None
        )
        steps = int(head.num_inference_timesteps)
        if steps < 1:
            raise ValueError("num_inference_timesteps must be positive")
        timesteps = tuple(
            (
                torch.full(
                    (len(reference),),
                    int(step / steps * head.num_timestep_buckets),
                    dtype=torch.long,
                    device=actions.device,
                )
                for step in range(steps)
            )
        )
        state_condition = head.state_adaln_condition(state_features)
        for timestep in timesteps:
            actions = self.step(
                actions, state_features, cache, mask, positions, timestep, state_condition, steps
            )
        return actions


class TorchLeanWAMRuntime:

    def __init__(self, model, options, *, amp_dtype=None):
        if not model.use_mot:
            raise ValueError("FutureExtractor inference acceleration currently requires a MoT model")
        self.model, self.options = (model, options)
        self.amp_dtype = amp_dtype
        self.device = next(model.action_model.parameters()).device
        if self.device.type != "cuda" and (options["qwen_dino_parallel"] or options["cuda_graph"]):
            raise ValueError("qwen_dino_parallel and cuda_graph require a CUDA deployment device")
        if options["qwen_dino_parallel"] and (not model.use_dino):
            raise ValueError("qwen_dino_parallel requires use_dino=true")
        self.lock = threading.RLock()
        self.stream = torch.cuda.Stream(device=self.device) if options["qwen_dino_parallel"] else None
        compact = (
            options.get("compact_action_kv", False)
            and "A" not in model.action_model.mot.current_groups
            and (set(model.action_model.mot.action_groups) == {"C", "A"})
        )
        self.action_loop = (
            CompiledActionLoop(
                model.action_model, compile_step=options["compile_action"], compact_action_kv=compact
            )
            if options["compile_action"] or compact
            else None
        )
        self.dino_graph = (
            CudaGraphCall(self._dino, self.device) if options["cuda_graph"] and model.use_dino else None
        )
        self.head_graph = CudaGraphCall(self._head, self.device) if options["cuda_graph"] else None

    def close(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.dino_graph = self.head_graph = self.action_loop = None

    def prepare(self, examples):
        model = self.model
        images = [to_pil_preserve(sample["image"]) for sample in examples]
        instructions = [sample["lang"] for sample in examples]
        state = [sample["state"] for sample in examples] if "state" in examples[0] else None
        instructions, state = model._route_state(instructions, state)
        ids = model._camera_indices(examples) if model.use_aug_reki else None
        views = model._prepare_camera_views(images, ids)
        camera_kwargs = {"camera_indices": ids} if ids is not None else {}
        qwen = model.qwen_vl_interface.build_qwenvl_inputs(
            images=views, instructions=instructions, **camera_kwargs
        )
        core = model.qwen_vl_interface.model.model
        if "mm_token_type_ids" in qwen and hasattr(core, "get_rope_index"):
            qwen["position_ids"], core.rope_deltas = core.get_rope_index(
                qwen["input_ids"],
                mm_token_type_ids=qwen["mm_token_type_ids"],
                image_grid_thw=qwen.get("image_grid_thw"),
                attention_mask=qwen.get("attention_mask"),
            )
        dtype = next(model.action_model.parameters()).dtype
        state = model._state_to_action_tensor(state, torch.empty((), device=self.device, dtype=dtype))
        dino = None
        if model.use_dino:
            parameter = next(model.dino_vision_encoder.parameters())
            pixels = model.dino_image_processor(
                images=[im for sample in views for im in sample], return_tensors="pt", do_resize=False
            )["pixel_values"].to(device=parameter.device, dtype=parameter.dtype)
            actual_ids = ids if ids is not None else [list(range(model.num_camera_views)) for _ in views]
            padding_mask = None
            if model.use_aug_reki:
                h, w = (model.observation_size[1] // 16, model.observation_size[0] // 16)
                special = model.action_model.dino_view_merger.num_special_tokens
                lengths = [
                    sum((special + (h * w if index == 0 else h * w // 4) for index in row))
                    for row in actual_ids
                ]
                lengths_gpu = torch.tensor(lengths, device=self.device)
                padding_mask = torch.arange(max(lengths), device=self.device)[None] >= lengths_gpu[:, None]
            dino = {
                "pixels": pixels,
                "camera_indices": actual_ids,
                "batch": len(views),
                "padding_mask": padding_mask,
            }
        return {"qwen": qwen, "dino": dino, "state": state, "camera_indices": ids, "batch": len(examples)}

    def _dino(self, inputs):
        model = self.model
        tokens = model._extract_dino_tokens(inputs["pixels"])
        ids, batch = (inputs["camera_indices"], inputs["batch"])
        grid = (model.observation_size[1] // 16, model.observation_size[0] // 16)
        if model.use_aug_reki:
            tokens = model.action_model.dino_view_merger.variable_views(
                tokens, grid, ids, padding_mask=inputs["padding_mask"]
            )
        else:
            tokens = tokens.reshape(batch, model.num_camera_views, tokens.shape[1], tokens.shape[2])
            tokens = model.action_model.dino_view_merger(tokens, grid)
        return model._mot_current_tokens(tokens, batch, camera_indices=ids)

    def _qwen(self, inputs):
        model = self.model
        output = model.qwen_vl_interface.model.model(
            **inputs, output_hidden_states=False, return_dict=True, use_cache=False
        )
        dtype = next(model.action_model.parameters()).dtype
        context = output.last_hidden_state.to(dtype)
        mask = inputs["attention_mask"].bool()
        return (context, mask)

    def _head(self, inputs):
        if self.action_loop is not None:
            return self.action_loop(inputs)
        return self.model.action_model.mot.predict_action(self.model.action_model, **inputs)

    @torch.inference_mode()
    def predict_prepared(self, prepared):
        with self.lock, torch.autocast(
            device_type=self.device.type,
            enabled=self.amp_dtype is not None,
            dtype=self.amp_dtype or torch.bfloat16,
        ):
            model = self.model
            dino = prepared["dino"]
            if self.dino_graph is not None:
                self.dino_graph.prepare(dino)
            if self.stream is not None:
                main = torch.cuda.current_stream(self.device)
                self.stream.wait_stream(main)
                with torch.cuda.stream(self.stream):
                    tree_map(lambda value: value.record_stream(self.stream), dino)
                    current = (self.dino_graph or self._dino)(dino)
            elif dino is not None:
                current = (self.dino_graph or self._dino)(dino)
            else:
                current = model.action_model.mot.current_queries.expand(prepared["batch"], -1, -1)
            context, mask = self._qwen(prepared["qwen"])
            if self.stream is not None:
                main.wait_stream(self.stream)
                current.record_stream(main)
            reference = context[-1] if isinstance(context, tuple) else context
            current_mask = None
            head = model.action_model
            noise = torch.randn(
                len(reference),
                head.action_horizon,
                head.action_dim,
                device=reference.device,
                dtype=reference.dtype,
            )
            inputs = {
                "context": context,
                "current": current,
                "state": prepared["state"],
                "context_mask": mask,
                "current_mask": current_mask,
                "noise": noise,
            }
            if self.head_graph is not None:
                actions = self.head_graph(
                    inputs, extra_key=(head.action_horizon, head.num_inference_timesteps)
                )
            else:
                actions = self._head(inputs)
            return actions.clone()

    def predict(self, examples):
        with self.lock:
            actions = self.predict_prepared(self.prepare(examples))
            return {"normalized_actions": actions.float().cpu().numpy()}
