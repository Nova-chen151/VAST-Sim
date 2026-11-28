"""Map encoder + continuous agent encoder + action flow velocity decoder."""

from __future__ import annotations

from typing import Any, Dict

from torch import Tensor, nn

from .map_encoder import MapEncoder


class SceneDecoder(nn.Module):
    def __init__(
        self,
        map_encoder: MapEncoder,
        agent_encoder: nn.Module,
        flow_decoder: nn.Module,
    ) -> None:
        super().__init__()
        self.map_encoder = map_encoder
        self.agent_encoder = agent_encoder
        self.flow_decoder = flow_decoder

    def encode_map(self, tokenized_map: Dict[str, Tensor]) -> Dict[str, Tensor] | None:
        # Train-mode map dropout must keep its original per-forward draws.
        return None if self.training else self.map_encoder(tokenized_map)

    def encode_scene(
        self, tokenized_map: Dict[str, Tensor], agent: Dict[str, Tensor],
        *, map_feature: Dict[str, Tensor] | None = None,
    ) -> Dict[str, Any]:
        if map_feature is None or self.training:
            map_feature = self.map_encoder(tokenized_map)
        agent_id = agent.get("id")
        if "id_is_stable" in agent and not bool(agent["id_is_stable"]):
            agent_id = None
        scene = self.agent_encoder(
            position=agent["history_position"],
            heading=agent["history_heading"],
            velocity=agent["history_velocity"],
            valid_mask=agent["history_valid"],
            agent_type=agent["type"],
            agent_shape=agent["shape"],
            agent_batch=agent["batch"],
            num_graphs=int(agent["num_graphs"]),
            map_feature=map_feature,
            agent_id=agent_id,
        )
        scene.update(
            {
                "agent_batch": agent["batch"],
                "agent_position": agent["history_position"][:, -1],
                "agent_heading": agent["history_heading"][:, -1],
                "agent_type": agent["type"],
                "agent_id": (
                    agent_id
                    if agent_id is not None
                    else
                    agent["batch"].new_full((agent["batch"].shape[0],), -1),
                ),
                "num_graphs": agent["num_graphs"],
            }
        )
        return scene

    def velocity(
        self,
        noisy_action: Tensor,
        flow_time: Tensor,
        scene: Dict[str, Any],
        agent_type: Tensor,
        future_valid: Tensor,
        *, prepared_flow_context=None,
    ) -> Tensor:
        interaction_graph = scene.get("future_interaction_graph")
        if interaction_graph is None:
            interaction_graph = self.flow_decoder.prepare_interaction_graph(
                agent_position=scene["agent_position"],
                agent_heading=scene["agent_heading"],
                agent_type=agent_type,
                agent_batch=scene["agent_batch"],
                future_valid=future_valid,
                num_graphs=int(scene["num_graphs"]),
            )
            if interaction_graph is not None:
                scene["future_interaction_graph"] = interaction_graph
        prepared_kwargs = ({} if prepared_flow_context is None else
                           {"prepared_flow_context": prepared_flow_context})
        return self.flow_decoder(
            noisy_action,
            flow_time,
            scene["agent_context"],
            agent_type,
            future_valid,
            agent_batch=scene["agent_batch"],
            agent_position=scene["agent_position"],
            agent_heading=scene["agent_heading"],
            num_graphs=int(scene["num_graphs"]),
            interaction_graph=interaction_graph,
            **prepared_kwargs,
        )

    def prepare_velocity_context(self, scene, agent_type, future_valid):
        """Prepare immutable inputs once per ODE solve, never recurrent state."""
        prepare = getattr(self.flow_decoder, "prepare_flow_context", None)
        return (None if prepare is None else
                prepare(scene["agent_context"], agent_type, future_valid))

    def forward(
        self,
        tokenized_map: Dict[str, Tensor],
        agent: Dict[str, Tensor],
        noisy_action: Tensor,
        flow_time: Tensor,
        future_valid: Tensor,
    ) -> Dict[str, Any]:
        scene = self.encode_scene(tokenized_map, agent)
        prepared = self.prepare_velocity_context(scene, agent["type"], future_valid)
        prepared_kwargs = {} if prepared is None else {"prepared_flow_context": prepared}
        interaction_graph = self.flow_decoder.prepare_interaction_graph(
            agent_position=scene["agent_position"],
            agent_heading=scene["agent_heading"],
            agent_type=agent["type"],
            agent_batch=scene["agent_batch"],
            future_valid=future_valid,
            num_graphs=int(scene["num_graphs"]),
        )
        flow_output = self.flow_decoder(
            noisy_action,
            flow_time,
            scene["agent_context"],
            agent["type"],
            future_valid,
            agent_batch=scene["agent_batch"],
            agent_position=scene["agent_position"],
            agent_heading=scene["agent_heading"],
            num_graphs=int(scene["num_graphs"]),
            interaction_graph=interaction_graph,
            return_aux=True,
            **prepared_kwargs,
        )
        scene.update(flow_output)
        return scene
