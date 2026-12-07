# Buffer to stage the data to be written
# TODO: Verification Pending
import time
import math
import numpy as np
#import matplotlib.pyplot as plt
from tqdm import tqdm
from scalesim.memory.write_port import write_port


class write_buffer:
    def __init__(self):
        # Buffer properties: User specified
        self.total_size_bytes = 128
        self.word_size = 1
        self.active_buf_frac = 0.9

        # Buffer properties: Calculated
        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * self.active_buf_frac))
        self.drain_buf_size = self.total_size_elems - self.active_buf_size

        # Backing interface properties
        self.backing_buffer = write_port()
        self.req_gen_bandwidth = 100

        # Status of the buffer
        self.free_space = self.total_size_elems
        self.drain_buf_start_line_id = 0
        self.drain_buf_end_line_id = 0

        # Helper data structures for faster execution
        self.line_idx = 0
        self.current_line = np.ones((1, 1)) * -1
        self.max_cache_lines = 2 ** 10              # TODO: This is arbitrary, check if this can be tuned
        self.trace_matrix_cache = np.zeros((1, 1))

        # Access counts
        self.num_access = 0

        # Trace matrix
        self.trace_matrix = np.zeros((1, 1))
        self.cycles_vec = np.zeros((1, 1))

        # Flags
        # This variable determines where the new requests should be buffered
        # 0: Directly in the drain buffer
        # 1: In the active buffer, while the drain buffer is flushed
        self.state = 0
        self.drain_end_cycle = 0

        self.trace_valid = False
        # Fixing ISSUE #10
        self.trace_matrix_cache_empty = True
        self.trace_matrix_empty = True

    #
    def set_params(self, backing_buf_obj,
                   total_size_bytes=128, word_size=1, active_buf_frac=0.9,
                   backing_buf_bw=100
                   ):
        self.total_size_bytes = total_size_bytes
        self.word_size = word_size

        assert 0.5 <= active_buf_frac < 1, "Valid active buf frac [0.5,1)"
        self.active_buf_frac = active_buf_frac

        self.backing_buffer = backing_buf_obj
        self.req_gen_bandwidth = backing_buf_bw

        self.total_size_elems = math.floor(self.total_size_bytes / self.word_size)
        self.active_buf_size = int(math.ceil(self.total_size_elems * self.active_buf_frac))
        self.drain_buf_size = self.total_size_elems - self.active_buf_size
        self.free_space = self.total_size_elems

    #
    def reset(self):
        self.total_size_bytes = 128
        self.word_size = 1
        self.active_buf_frac = 0.9

        self.backing_buffer = write_buffer()
        self.req_gen_bandwidth = 100

        self.free_space = self.total_size_elems
        self.active_buf_contents = []
        self.drain_buf_contents = []
        self.drain_end_cycle = 0

        self.trace_matrix = np.zeros((1, 1))

        self.num_access = 0
        self.state = 0

        self.trace_valid = False
        # Fixing ISSUE #10
        self.trace_matrix_cache_empty = True
        self.trace_matrix_empty = True

    #
    def store_to_trace_mat_cache(self, elem):
        if elem == -1:
            return

        # Initialize current_line if it's empty
        if self.current_line.shape == (1,1):
            self.current_line = np.full((1, self.req_gen_bandwidth), -1, dtype=int)

        self.current_line[0, self.line_idx] = elem
        self.line_idx += 1
        self.free_space -= 1

        # Check if line is full
        if self.line_idx >= self.req_gen_bandwidth:
            # Store to the cache matrix
            if self.trace_matrix_cache_empty:
                self.trace_matrix_cache = self.current_line.copy()
                self.trace_matrix_cache_empty = False
            else:
                self.trace_matrix_cache = np.concatenate((self.trace_matrix_cache, self.current_line), axis=0)

            # Reset current line
            self.current_line = np.full((1, 1), -1, dtype=int)
            self.line_idx = 0

            # Check if cache is full and needs to be flushed
            if self.trace_matrix_cache.shape[0] >= self.max_cache_lines:
                self.append_to_trace_mat()

    #
    def append_to_trace_mat(self, force=False):
        if force:   # This forces the contents for self.current_line and self.trace_matrix cache to be dumped
            if self.line_idx != 0:
                if self.trace_matrix_cache_empty:
                    self.trace_matrix_cache = self.current_line.copy()
                    self.trace_matrix_cache_empty = False
                else:
                    self.trace_matrix_cache = np.concatenate((self.trace_matrix_cache, self.current_line), axis=0)

                self.current_line = np.full((1, 1), -1, dtype=int)
                self.line_idx = 0
                
        if self.trace_matrix_cache_empty:
            return

        if self.trace_matrix_empty:
            self.trace_matrix = self.trace_matrix_cache.copy()
            self.drain_buf_start_line_id = 0
            self.trace_matrix_empty = False
        else:
            self.trace_matrix = np.concatenate((self.trace_matrix, self.trace_matrix_cache), axis=0)

        self.trace_matrix_cache = np.zeros((1,1))
        self.trace_matrix_cache_empty = True

    #
    def service_writes(self, incoming_requests_arr_np, incoming_cycles_arr_np):
        assert incoming_cycles_arr_np.shape[0] == incoming_requests_arr_np.shape[0], 'Cycles and requests do not match'
        
        # Pre-allocate output array for better performance
        num_requests = incoming_requests_arr_np.shape[0]
        out_cycles_arr = np.zeros((num_requests, 1), dtype=int)
        offset = 0

        # Add progress bar for long operations
        pbar = tqdm(range(num_requests), desc="Processing write requests", disable=True)

        for i in pbar:
            row = incoming_requests_arr_np[i]
            cycle = incoming_cycles_arr_np[i]
            current_cycle = cycle[0] + offset

            # Filter out invalid addresses (-1) to reduce iterations
            valid_elems = row[row != -1]
            
            for elem in valid_elems:
                self.store_to_trace_mat_cache(elem)

                if current_cycle < self.drain_end_cycle:
                    if not self.free_space > 0:
                        offset += max(self.drain_end_cycle - current_cycle, 0)
                        current_cycle = self.drain_end_cycle

                elif self.free_space < (self.total_size_elems - self.drain_buf_size):
                    self.append_to_trace_mat(force=True)
                    self.drain_end_cycle = self.empty_drain_buf(empty_start_cycle=current_cycle)

            out_cycles_arr[i] = current_cycle

        return out_cycles_arr

    #
    def empty_drain_buf(self, empty_start_cycle=0):

        lines_to_fill_dbuf = int(math.ceil(self.drain_buf_size / self.req_gen_bandwidth))
        self.drain_buf_end_line_id = self.drain_buf_start_line_id + lines_to_fill_dbuf
        self.drain_buf_end_line_id = min(self.drain_buf_end_line_id, self.trace_matrix.shape[0])

        requests_arr_np = self.trace_matrix[self.drain_buf_start_line_id: self.drain_buf_end_line_id, :]
        num_lines = requests_arr_np.shape[0]

        # Calculate data size more efficiently
        data_sz_to_drain = num_lines * requests_arr_np.shape[1]
        # Adjust for -1 elements in the last row
        last_row = requests_arr_np[-1, :]
        data_sz_to_drain -= np.sum(last_row == -1)
        self.num_access += data_sz_to_drain

        # Create cycles array more efficiently
        cycles_arr = np.arange(empty_start_cycle, empty_start_cycle + num_lines).reshape(-1, 1)
        serviced_cycles_arr = self.backing_buffer.service_writes(requests_arr_np, cycles_arr)

        # Assign the cycles vector which will be used to generate the complete trace
        if not self.trace_valid:
            self.cycles_vec = serviced_cycles_arr
            self.trace_valid = True
        else:
            self.cycles_vec = np.concatenate((self.cycles_vec, serviced_cycles_arr), axis=0)

        service_end_cycle = serviced_cycles_arr[-1][0]
        self.free_space += data_sz_to_drain

        self.drain_buf_start_line_id = self.drain_buf_end_line_id
        return service_end_cycle

    #
    def empty_all_buffers(self, cycle):
        self.append_to_trace_mat(force=True)

        if self.trace_matrix_empty:
           return

        # Add progress bar for buffer draining
        total_lines = self.trace_matrix.shape[0] - self.drain_buf_start_line_id
        pbar = tqdm(total=total_lines, desc="Draining write buffers", disable=True)

        while self.drain_buf_start_line_id < self.trace_matrix.shape[0]:
            lines_before = self.drain_buf_start_line_id
            self.drain_end_cycle = self.empty_drain_buf(empty_start_cycle=cycle)
            cycle = self.drain_end_cycle + 1
            
            # Update progress bar
            lines_processed = self.drain_buf_start_line_id - lines_before
            pbar.update(lines_processed)
        
        pbar.close()

    #
    def get_trace_matrix(self):
        if not self.trace_valid:
            print('No trace has been generated yet')
            return

        trace_matrix = np.concatenate((self.cycles_vec, self.trace_matrix), axis=1)

        return trace_matrix

    #
    def get_free_space(self):
        return self.free_space

    #
    def get_num_accesses(self):
        assert self.trace_valid, 'Traces not ready yet'
        return self.num_access

    #
    def get_external_access_start_stop_cycles(self):
        assert self.trace_valid, 'Traces not ready yet'
        start_cycle = self.cycles_vec[0][0]
        end_cycle = self.cycles_vec[-1][0]

        return start_cycle, end_cycle

    #
    def print_trace(self, filename):
        if not self.trace_valid:
            print('No trace has been generated yet')
            return
        trace_matrix = self.get_trace_matrix()
        np.savetxt(filename, trace_matrix, fmt='%s', delimiter=",")
