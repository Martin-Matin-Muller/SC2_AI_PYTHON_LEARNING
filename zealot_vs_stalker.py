"""1 Stalker vs 1 Zealot arena (roadmap step 2.1).

StalkerBot (player 1) runs the arena: it spawns both units with debug commands,
detects the end of each fight, cleans up and respawns. No economy at all.
ZealotBot (player 2) only tells its Zealot to attack the Stalker.

The Stalker uses plain attack (baseline #1: attack-move).
"""

from loguru import logger

from sc2 import maps
from sc2.bot_ai import BotAI
from sc2.data import Race
from sc2.ids.unit_typeid import UnitTypeId
from sc2.main import run_game
from sc2.player import Bot

from utils.log_setup import new_log_path, setup_logging

N_FIGHTS = 50
SPAWN_DISTANCE = 8  # distance between the two units at spawn (Stalker range is 6)
FIGHT_TIMEOUT = 22.4 * 60  # game loops (22.4 per game second): 60 s max per fight


class ZealotBot(BotAI):
    async def on_step(self, iteration: int):
        stalkers = self.enemy_units(UnitTypeId.STALKER)
        if not stalkers:
            return
        for zealot in self.units(UnitTypeId.ZEALOT):
            zealot.attack(stalkers.closest_to(zealot))


class StalkerBot(BotAI):
    async def on_start(self):
        # Phases: "spawn" -> "wait_spawn" -> "fight" -> "cleanup" -> "spawn" ...
        self.phase = "spawn"
        self.fight_start_loop = 0
        self.results = {"win": 0, "loss": 0, "draw": 0}
        self.arena_center = self.game_info.map_center

    async def on_step(self, iteration: int):
        stalkers = self.units(UnitTypeId.STALKER)
        zealots = self.enemy_units(UnitTypeId.ZEALOT)

        if self.phase == "spawn":
            if sum(self.results.values()) >= N_FIGHTS:
                logger.info(f"Done: {self.results}")
                await self.client.leave()
                return
            stalker_pos = self.arena_center.offset((-SPAWN_DISTANCE / 2, 0))
            zealot_pos = self.arena_center.offset((SPAWN_DISTANCE / 2, 0))
            await self.client.debug_create_unit(
                [
                    [UnitTypeId.STALKER, 1, stalker_pos, 1],
                    [UnitTypeId.ZEALOT, 1, zealot_pos, 2],
                ]
            )
            # Debug commands take effect on a later step: wait until both units exist.
            self.phase = "wait_spawn"

        elif self.phase == "wait_spawn":
            if stalkers and zealots:
                self.fight_start_loop = self.state.game_loop
                self.phase = "fight"

        elif self.phase == "fight":
            timed_out = self.state.game_loop - self.fight_start_loop > FIGHT_TIMEOUT
            if not stalkers or not zealots or timed_out:
                if timed_out:
                    outcome = "draw"
                elif stalkers:
                    outcome = "win"
                else:
                    outcome = "loss"
                self.results[outcome] += 1
                hp_left = stalkers.first.health + stalkers.first.shield if stalkers else 0
                logger.info(f"Fight {sum(self.results.values())}: {outcome} (Stalker HP+shield left: {hp_left}) {self.results}")
                # Remove the survivor(s) so the next fight starts clean.
                survivors = [u.tag for u in stalkers | zealots]
                if survivors:
                    await self.client.debug_kill_unit(survivors)
                self.phase = "cleanup"
                return

            for stalker in stalkers:
                stalker.attack(zealots.closest_to(stalker))

        elif self.phase == "cleanup":
            if not stalkers and not zealots:
                self.phase = "spawn"


if __name__ == "__main__":
    setup_logging(new_log_path("zealot_vs_stalker"))
    run_game(
        maps.get("PylonAIE_v4"),
        [
            Bot(Race.Protoss, StalkerBot()),
            Bot(Race.Protoss, ZealotBot()),
        ],
        realtime=False,
    )
