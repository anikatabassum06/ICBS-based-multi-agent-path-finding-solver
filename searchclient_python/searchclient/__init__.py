"""
icbs_lowlevel_module
--------------------
Modularised implementation of the ICBS low-level planners.

Module layout
-------------
icbs_constraints.py       Constraint dataclass
icbs_grid_bfs.py           bfs — BFS distance grid (walls only)
icbs_conflict_avoidance_table.py           build_cat — conflict-avoidance table
icbs_goal_heuristics.py  Goal location, distance maps, goal check,
                         admissible heuristics (base + box penalty)
icbs_state_keys.py     _single_key (all-box state key),
                         _violates_clear (any-colour box check)
icbs_single_agent_search.py        low_level_single — single-agent constrained A*
icbs_joint_search.py         joint_low_level_group — joint A* for meta-agents
icbs_lowlevel_api.py         Compatibility shim re-exporting all public names
"""
