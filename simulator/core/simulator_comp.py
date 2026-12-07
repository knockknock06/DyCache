"""Dense GEMM timing extracted from Focus SimulatorComp."""

import os

from arch.accelerator import Accelerator
from scalesim.scale_sim import scalesim
from utils.utils import set_csv_column, set_file_row


class SimulatorComp:
    def __init__(self, accelerator: Accelerator, scalesim_work_dir=None):
        self.accelerator = accelerator
        self.compression_ratio_list = []
        # Optional private config/topology/log directory for independent runs.
        self.scalesim_work_dir = scalesim_work_dir

    def get_linear_m_size(self, layer_config):
        if "m_size" in layer_config:
            return layer_config["m_size"]
        return layer_config["seq_len"]

    def run_gemm_dense(self, M_size, N_size, K_size):
        '''weight stationary systolic array'''

        m_tile_size = 1024

        M_num_tile = (M_size + m_tile_size - 1) // m_tile_size
        if M_num_tile == 0:
            return 0
        m_input_size = (M_size + M_num_tile - 1) // M_num_tile

        compute_cycles = 0

        n_tile_size = self.accelerator.systolic_config["array_height"]
        k_tile_size = self.accelerator.systolic_config["array_width"]

        compute_cycles += self.call_scalesim(m_input_size, n_tile_size, k_tile_size) * M_num_tile

        N_repeat = (N_size + n_tile_size - 1) // n_tile_size
        K_repeat = (K_size + k_tile_size - 1) // k_tile_size

        compute_cycles *= N_repeat * K_repeat

        return compute_cycles

    def run_gate_up_proj_act_dense(self, layer_config):
        M_size = self.get_linear_m_size(layer_config)
        N_size = layer_config['out_features']
        K_size = layer_config['in_features']

        fused_proj_cycles = self.run_gemm_dense(
            M_size,
            2 * layer_config['out_features'],
            layer_config['in_features'],
        )
        array_width = self.accelerator.systolic_config["array_width"]
        activation_cycles = (M_size * N_size + array_width - 1) // array_width
        compute_cycles = max(fused_proj_cycles, activation_cycles)
        num_ops = 2 * M_size * N_size * K_size + M_size * N_size
        dense_ops = num_ops
        return compute_cycles, num_ops, dense_ops

    def call_scalesim(self, M_size, N_size, K_size, verbose=False):
        """
        Call the scalesim with the given matrix sizes.
        """
        if self.scalesim_work_dir is None:
            config = os.path.join(os.path.dirname(__file__), "scalesim_cfg/config.cfg")
            topology = os.path.join(os.path.dirname(__file__), "scalesim_cfg/gemm.csv")
        else:
            config = os.path.join(self.scalesim_work_dir, "config.cfg")
            topology = os.path.join(self.scalesim_work_dir, "gemm.csv")
        gemm_input = True

        set_csv_column(topology, "M", M_size)
        set_csv_column(topology, "N", N_size)
        set_csv_column(topology, "K", K_size)

        set_file_row(config, "ArrayHeight", str(self.accelerator.systolic_config['array_height']))
        set_file_row(config, "ArrayWidth", str(self.accelerator.systolic_config['array_width']))

        s = scalesim(save_disk_space=True, verbose=verbose,
                    config=config,
                    topology=topology,
                    input_type_gemm=gemm_input)

        top_path = (
            os.path.join(os.path.dirname(__file__), 'scalesim_logs')
            if self.scalesim_work_dir is None
            else os.path.join(self.scalesim_work_dir, 'scalesim_logs')
        )
        s.run_scale(top_path=top_path)
        compute_cycles = s.get_total_cycles()
        return compute_cycles
