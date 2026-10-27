module custom_node_cycle_tb;
 import rt_backend_v1_node_pkg::*;
 reg clock=0,reset=1;always #5 clock=~clock;
 integer cycle=0,base=-1;always @(posedge clock)if(!reset)cycle<=cycle+1;
 wire prep_ready,prep_valid;reg prep_req=0;wire [703:0] prepared;wire [95:0] inverse;wire [71:0] compact;
 wire [575:0] prep_packet={96'h3f8000000000000000000000,96'hbf8000003e8000003e800000,384'd0};
 RtInstancePreparedCompute prepare(.clk(clock),.reset(reset),.request_valid(prep_req),.request_ready(prep_ready),.request_data(prep_packet),.request_context(704'd0),.prepare_only(1'b1),.request_tag(16'd0),.request_context_tag(16'd0),.response_valid(prep_valid),.response_ready(1'b0),.response_data(prepared),.response_tag(),.response_context_tag(),.hit(),.status(),.response_inverse_direction(inverse));
 RtBackendV1RayPrepPack pack(prepared,compact);
 logic start_valid;logic [1:0] start_context;wire start_ready;numeric_operand_t operand;numeric_header_t header;
 logic [2591:0] work_flat;wire [2:0][863:0] work_view=work_flat;wire [2:0] completed;logic [1:0] result_select;
 wire write_valid,child_done;wire [1:0] write_context;wire [2:0] child;wire [31:0] near_t,far_t;
 wire result_valid;wire [3:0] status;wire [5:0] hits;wire [2:0] count;wire [17:0] order;
 RtBackendV1NodeCustomNumericWork dut(.clock(clock),.reset(reset),.start_valid(start_valid),.start_ready(start_ready),.start_fault(1'b0),.start_operand(operand),.start_context(start_context),.ray_prep_view({3{compact}}),.work_view(work_view),.result_select(result_select),.completed(completed),.numeric_write_valid(write_valid),.numeric_context(write_context),.numeric_child(child),.numeric_near(near_t),.numeric_far(far_t),.numeric_child_done(child_done),.start_header(header),.start_node_status(4'd0),.start_committed_t_bits(32'h41800000),.result_valid(result_valid),.result_ready(1'b1),.result_fault(),.result_node_status(status),.result_evaluated_mask(),.result_hit_mask(hits),.result_near_bits(),.result_candidate_count(count),.result_ordered_slots(order));
 always @*begin
  operand='0;operand.origin_bits=96'hbf8000003e8000003e800000;operand.direction_bits=96'h3f8000000000000000000000;operand.inverse_direction_bits=inverse;operand.t_max_bits=32'h41800000;operand.cull_mask=255;
  header='0;header.active_children=63;header.exponent_x=8;header.exponent_y=8;header.exponent_z=8;header.ray_mask=255;
  start_valid=base>=0 && cycle>=base && cycle<base+3;start_context=2'(cycle-base);
  result_select=completed[0]?0:completed[1]?1:2;
 end
 integer done=0;
 always @(posedge clock)if(!reset && base>=0)begin
  if(start_valid && start_ready)$display("START %0d %0d",start_context,cycle-base);
  if(write_valid)begin
    work_flat[int'(write_context)*864+672+int'(child)*32+:32]<=near_t;
    $display("BOX %0d %0d %0d",write_context,child,cycle-base);
  end
  if(result_valid)begin
    $display("NODE_DONE %0d %0d",result_select,cycle-base);done<=done+1;
    if(status || hits!=63 || count!=6 || order!=18'h2c688)$fatal(1,"bad numeric");
    if(done==2)$finish;
  end
  if(cycle-base>1000)$fatal(1,"timeout");
 end
 initial begin
  work_flat=0;
  for(integer c=0;c<3;c++)for(integer k=0;k<6;k++)begin
    work_flat[c*864+(6+k)*8+:8]=1;work_flat[c*864+(18+k)*8+:8]=1;
    work_flat[c*864+(24+k)*8+:8]=8'(k);work_flat[c*864+(30+k)*8+:8]=8'(k+1);
  end
  repeat(3)@(negedge clock);reset=0;prep_req=1;
  @(negedge clock);prep_req=0;wait(prep_valid);@(negedge clock);base=cycle;
 end
endmodule
