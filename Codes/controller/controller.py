# Ryu imports for OpenFlow protocol handling
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, DEAD_DISPATCHER
from ryu.controller.handler import set_ev_cls
from ryu.lib import hub

# Custom switch base class (OpenFlow 1.3 implementation)
# from utils.switch import SimpleSwitch13
from switchm import SimpleSwitch13

from datetime import datetime
import os

# ML & Data handling
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score


class SimpleMonitor13(SimpleSwitch13):
    """
    This controller extends SimpleSwitch13 to:
    1. Collect flow statistics from switches periodically.
    2. Train a RandomForest ML model on historical traffic data.
    3. Predict DDoS attacks in real-time using new flow stats.
    """

    def __init__(self, *args, **kwargs):
        super(SimpleMonitor13, self).__init__(*args, **kwargs)

        # Dictionary of datapath IDs to datapath objects (for multi-switch networks)
        self.datapaths = {}

        # Initialize prediction file with headers
        self._initialize_prediction_file()

        # Start monitoring thread to periodically request stats
        self.monitor_thread = hub.spawn(self._monitor)

        # Measure training time
        start = datetime.now()
        self.flow_training()
        end = datetime.now()

        print("Training time: ", (end - start))

    def _initialize_prediction_file(self):
        """Initialize the prediction file with proper headers"""
        with open("PredictFlowStatsfile.csv", "w") as file0:
            file0.write(
                'timestamp,datapath_id,flow_id,ip_src,tp_src,ip_dst,tp_dst,ip_proto,icmp_code,icmp_type,'
                'flow_duration_sec,flow_duration_nsec,idle_timeout,hard_timeout,flags,packet_count,byte_count,'
                'packet_count_per_second,packet_count_per_nsecond,byte_count_per_second,byte_count_per_nsecond\n'
            )

    # Track switches joining/leaving the network
    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def _state_change_handler(self, ev):
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            # New switch connected
            if datapath.id not in self.datapaths:
                # self.logger.debug('Register datapath: %016x', datapath.id)
                print(f"Switch {datapath.id} connected.")
                self.datapaths[datapath.id] = datapath
        elif ev.state == DEAD_DISPATCHER:
            # Switch disconnected
            if datapath.id in self.datapaths:
                print(f"Switch {datapath.id} disconnected.")
                del self.datapaths[datapath.id]

    # Background monitoring loop
    def _monitor(self):
        while True:
            # Request stats from each connected switch
            for dp in self.datapaths.values():
                self._request_stats(dp)

            # Wait a bit for stats to be collected before prediction
            hub.sleep(2)
            
            # After collecting stats, run prediction
            self.flow_predict()
            
            # Wait 10 seconds between stat requests
            hub.sleep(8)

    # Send a request to the switch for flow stats
    def _request_stats(self, datapath):
        # self.logger.debug('Send stats request: %016x', datapath.id)
        print(f"Requesting stats from switch {datapath.id}...")
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    # Handler for flow stats replies from switches
    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev):
        timestamp = datetime.now().timestamp()

        # Append to existing prediction file instead of overwriting
        with open("PredictFlowStatsfile.csv", "a") as file0:
            body = ev.msg.body
            print(f"Received {len(body)} flows from switch {ev.msg.datapath.id}")

            # Default protocol-specific variables
            icmp_code = -1
            icmp_type = -1
            tp_src = 0
            tp_dst = 0

            # Iterate through flows with priority == 1
            for stat in sorted(
                [flow for flow in body if flow.priority == 1],
                key=lambda flow: (
                    flow.match.get('eth_type', 0),
                    flow.match.get('ipv4_src', '0.0.0.0'),
                    flow.match.get('ipv4_dst', '0.0.0.0'),
                    flow.match.get('ip_proto', 0)
                )
            ):
                # Check if required fields exist
                if 'ipv4_src' not in stat.match or 'ipv4_dst' not in stat.match:
                    continue
                    
                ip_src = stat.match['ipv4_src']
                ip_dst = stat.match['ipv4_dst']
                ip_proto = stat.match.get('ip_proto', 0)

                # Extract transport/ICMP info
                if ip_proto == 1:  # ICMP
                    icmp_code = stat.match.get('icmpv4_code', -1)
                    icmp_type = stat.match.get('icmpv4_type', -1)
                elif ip_proto == 6:  # TCP
                    tp_src = stat.match.get('tcp_src', 0)
                    tp_dst = stat.match.get('tcp_dst', 0)
                elif ip_proto == 17:  # UDP
                    tp_src = stat.match.get('udp_src', 0)
                    tp_dst = stat.match.get('udp_dst', 0)

                # Unique flow identifier
                flow_id = str(ip_src) + str(tp_src) + str(ip_dst) + str(tp_dst) + str(ip_proto)

                # Compute rates (handle divide-by-zero)
                try:
                    packet_count_per_second = stat.packet_count / max(stat.duration_sec, 1)
                    packet_count_per_nsecond = stat.packet_count / max(stat.duration_nsec, 1)
                except:
                    packet_count_per_second = 0
                    packet_count_per_nsecond = 0

                try:
                    byte_count_per_second = stat.byte_count / max(stat.duration_sec, 1)
                    byte_count_per_nsecond = stat.byte_count / max(stat.duration_nsec, 1)
                except:
                    byte_count_per_second = 0
                    byte_count_per_nsecond = 0

                # Write flow stats to prediction file
                file0.write("{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n".format(
                    timestamp, ev.msg.datapath.id, flow_id, ip_src, tp_src, ip_dst, tp_dst,
                    ip_proto, icmp_code, icmp_type, stat.duration_sec, stat.duration_nsec,
                    stat.idle_timeout, stat.hard_timeout, stat.flags, stat.packet_count, stat.byte_count,
                    packet_count_per_second, packet_count_per_nsecond, byte_count_per_second, byte_count_per_nsecond
                ))

    # Train the RandomForest model using collected historical flow stats
    def flow_training(self):
        print("Flow Training started...")
        
        try:
            # Check if training file exists
            if not os.path.exists('FlowStatsfile.csv'):
                print("ERROR: Training file 'FlowStatsfile.csv' not found!")
                # Create a dummy model for testing
                self.flow_model = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
                return

            # Load dataset
            flow_dataset = pd.read_csv('FlowStatsfile.csv')
            
            if flow_dataset.empty:
                print("ERROR: Training dataset is empty!")
                return

            print(f"Loaded {len(flow_dataset)} training samples")

            # Remove dots from IP address-related fields
            flow_dataset.iloc[:, 2] = flow_dataset.iloc[:, 2].str.replace('.', '')
            flow_dataset.iloc[:, 3] = flow_dataset.iloc[:, 3].str.replace('.', '')
            flow_dataset.iloc[:, 5] = flow_dataset.iloc[:, 5].str.replace('.', '')

            # Features & labels
            X_flow = flow_dataset.iloc[:, :-1].values.astype('float64')
            y_flow = flow_dataset.iloc[:, -1].values

            # Train/test split
            X_flow_train, X_flow_test, y_flow_train, y_flow_test = train_test_split(
                X_flow, y_flow, test_size=0.25, random_state=0
            )

            print(f"Training model with {len(X_flow_train)} samples...")

            # Train RandomForest model
            classifier = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
            self.flow_model = classifier.fit(X_flow_train, y_flow_train)

            # Evaluate model
            y_flow_pred = self.flow_model.predict(X_flow_test)
            cm = confusion_matrix(y_flow_test, y_flow_pred)
            acc = accuracy_score(y_flow_test, y_flow_pred)

            # Print results
            print("-" * 80)
            print("Training Results:")
            print(f"Confusion matrix:\n{cm}")
            print(f"Success accuracy = {acc * 100:.2f}%")
            print(f"Fail accuracy = {(1.0 - acc) * 100:.2f}%")
            print("-" * 80)
            
        except Exception as e:
            print(f"ERROR during training: {e}")
            # Create a dummy model to prevent crashes
            self.flow_model = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)

    # Predict traffic type using the trained model
    def flow_predict(self):
        try:
            print("Starting flow prediction...")
            
            # Check if prediction file exists and has data
            if not os.path.exists('PredictFlowStatsfile.csv'):
                print("Prediction file does not exist")
                return
                
            # Load prediction dataset
            predict_flow_dataset = pd.read_csv('PredictFlowStatsfile.csv')
            
            # Check if we have data beyond just headers
            if len(predict_flow_dataset) <= 1:
                print("No flow data available for prediction yet")
                return
                
            print(f"Loaded {len(predict_flow_dataset)} flows for prediction")

            # Check if model exists
            if not hasattr(self, 'flow_model'):
                print("Model not trained yet")
                return

            # Preprocess same as training data
            predict_flow_dataset_copy = predict_flow_dataset.copy()
            predict_flow_dataset_copy.iloc[:, 2] = predict_flow_dataset_copy.iloc[:, 2].astype(str).str.replace('.', '')
            predict_flow_dataset_copy.iloc[:, 3] = predict_flow_dataset_copy.iloc[:, 3].astype(str).str.replace('.', '')
            predict_flow_dataset_copy.iloc[:, 5] = predict_flow_dataset_copy.iloc[:, 5].astype(str).str.replace('.', '')

            # Features only
            X_predict_flow = predict_flow_dataset_copy.iloc[:, :].values.astype('float64')

            # Run predictions
            y_flow_pred = self.flow_model.predict(X_predict_flow)

            legitimate_traffic = 0
            ddos_traffic = 0
            victim = None

            for i, prediction in enumerate(y_flow_pred):
                if prediction == 0:
                    legitimate_traffic += 1
                else:
                    ddos_traffic += 1
                    # Fix the victim calculation - use the row index properly
                    if i < len(predict_flow_dataset):
                        victim_ip = str(predict_flow_dataset.iloc[i, 5])  # ip_dst column
                        # Extract host number from IP (assuming format like 10.0.0.x)
                        try:
                            victim = int(victim_ip.split('.')[-1])
                        except:
                            victim = 1  # fallback

            total_flows = len(y_flow_pred)
            legitimate_percentage = (legitimate_traffic / total_flows) * 100

            # Log prediction results
            print(f" Prediction Results:")
            print(f"   - Total flows analyzed: {total_flows}")
            print(f"   - Legitimate traffic: {legitimate_traffic} ({legitimate_percentage:.1f}%)")
            print(f"   - DDoS traffic: {ddos_traffic} ({100-legitimate_percentage:.1f}%)")
            
            print("=" * 80)
            if legitimate_percentage > 80:
                print("RESULT: Legitimate traffic detected.")
            else:
                print(" RESULT: DDoS traffic detected.")
                self.mitigation = 1
                if victim:
                    print(f" Victim is host: h{victim}")
            print("=" * 80)

            # Reset prediction file for next cycle (keep headers)
            self._initialize_prediction_file()

        except Exception as e:
            print(f" Error in flow_predict: {e}")
            print(f" Debug info: Check if training was successful and data is being collected")
            import traceback
            traceback.print_exc()