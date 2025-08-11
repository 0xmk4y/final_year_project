# Ryu event imports
from ryu.controller import ofp_event
from ryu.controller.handler import MAIN_DISPATCHER, DEAD_DISPATCHER
from ryu.controller.handler import set_ev_cls
from ryu.lib import hub

# Base switch controller (custom) import
from utils.switch1 import SimpleSwitch13

# For timing
from datetime import datetime

# Data science and ML libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score


class SimpleMonitor13(SimpleSwitch13):
    """
    Ryu-based monitoring controller that extends a base L2 switch (SimpleSwitch13)
    with traffic statistics collection, machine learning detection, and DDoS mitigation.
    """

    def __init__(self, *args, **kwargs):
        super(SimpleMonitor13, self).__init__(*args, **kwargs)

        # Store active datapaths (switches)
        self.datapaths = {}

        # Spawn a background thread to periodically request stats
        self.monitor_thread = hub.spawn(self._monitor)

        # Train the detection model
        start = datetime.now()
        self.flow_training()
        end = datetime.now()
        print("Training time: ", (end - start))

    # =============================
    # Datapath connection handling
    # =============================

    @set_ev_cls(ofp_event.EventOFPStateChange,
                [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def _state_change_handler(self, ev):
        """
        Register/unregister datapaths (switches) when they connect or disconnect.
        """
        datapath = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            if datapath.id not in self.datapaths:
                self.logger.debug('Register datapath: %016x', datapath.id)
                self.datapaths[datapath.id] = datapath
        elif ev.state == DEAD_DISPATCHER:
            if datapath.id in self.datapaths:
                self.logger.debug('Unregister datapath: %016x', datapath.id)
                del self.datapaths[datapath.id]

    # =============================
    # Monitoring loop
    # =============================

    def _monitor(self):
        """
        Periodically request flow statistics from all connected switches
        and run detection on collected data.
        """
        while True:
            for dp in self.datapaths.values():
                self._request_stats(dp)
            hub.sleep(10)  # Collect every 10 seconds
            self.flow_predict()

    def _request_stats(self, datapath):
        """
        Send an OFPFlowStatsRequest message to a datapath to get flow stats.
        """
        self.logger.debug('Send stats request: %016x', datapath.id)
        parser = datapath.ofproto_parser
        req = parser.OFPFlowStatsRequest(datapath)
        datapath.send_msg(req)

    # =============================
    # Flow statistics handler
    # =============================

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def _flow_stats_reply_handler(self, ev):
        """
        Handle flow stats reply, extract features, and save them for prediction.
        """
        timestamp = datetime.now().timestamp()

        # Output file for prediction dataset
        with open("PredictFlowStatsfile.csv", "w") as file0:
            # CSV header
            file0.write(
                'timestamp,datapath_id,flow_id,ip_src,tp_src,ip_dst,tp_dst,ip_proto,icmp_code,icmp_type,'
                'flow_duration_sec,flow_duration_nsec,idle_timeout,hard_timeout,flags,packet_count,byte_count,'
                'packet_count_per_second,packet_count_per_nsecond,byte_count_per_second,byte_count_per_nsecond\n'
            )

            body = ev.msg.body
            icmp_code = -1
            icmp_type = -1
            tp_src = 0
            tp_dst = 0

            # Only process priority=1 flows (normal forwarding rules)
            for stat in sorted(
                [flow for flow in body if (flow.priority == 1)],
                key=lambda flow: (
                    flow.match['eth_type'],
                    flow.match['ipv4_src'],
                    flow.match['ipv4_dst'],
                    flow.match['ip_proto']
                )
            ):
                ip_src = stat.match['ipv4_src']
                ip_dst = stat.match['ipv4_dst']
                ip_proto = stat.match['ip_proto']

                # Extract protocol-specific fields
                if ip_proto == 1:  # ICMP
                    icmp_code = stat.match['icmpv4_code']
                    icmp_type = stat.match['icmpv4_type']
                elif ip_proto == 6:  # TCP
                    tp_src = stat.match['tcp_src']
                    tp_dst = stat.match['tcp_dst']
                elif ip_proto == 17:  # UDP
                    tp_src = stat.match['udp_src']
                    tp_dst = stat.match['udp_dst']

                # Build flow ID (unique per connection)
                flow_id = f"{ip_src}{tp_src}{ip_dst}{tp_dst}{ip_proto}"

                # Compute rates
                try:
                    packet_count_per_second = stat.packet_count / stat.duration_sec
                    packet_count_per_nsecond = stat.packet_count / stat.duration_nsec
                except:
                    packet_count_per_second = 0
                    packet_count_per_nsecond = 0

                try:
                    byte_count_per_second = stat.byte_count / stat.duration_sec
                    byte_count_per_nsecond = stat.byte_count / stat.duration_nsec
                except:
                    byte_count_per_second = 0
                    byte_count_per_nsecond = 0

                # Write flow record
                file0.write(
                    f"{timestamp},{ev.msg.datapath.id},{flow_id},{ip_src},{tp_src},{ip_dst},{tp_dst},"
                    f"{ip_proto},{icmp_code},{icmp_type},{stat.duration_sec},{stat.duration_nsec},"
                    f"{stat.idle_timeout},{stat.hard_timeout},{stat.flags},{stat.packet_count},{stat.byte_count},"
                    f"{packet_count_per_second},{packet_count_per_nsecond},{byte_count_per_second},{byte_count_per_nsecond}\n"
                )

    # =============================
    # Model training
    # =============================

    def flow_training(self):
        """
        Train a RandomForest model using labeled flow statistics from 'FlowStatsfile.csv'.
        """
        self.logger.info("Flow Training ...")

        flow_dataset = pd.read_csv('FlowStatsfile.csv')

        # Remove dots from IP-like fields so they become numeric
        flow_dataset.iloc[:, 2] = flow_dataset.iloc[:, 2].str.replace('.', '')
        flow_dataset.iloc[:, 3] = flow_dataset.iloc[:, 3].str.replace('.', '')
        flow_dataset.iloc[:, 5] = flow_dataset.iloc[:, 5].str.replace('.', '')

        # Features (X) and labels (y)
        X_flow = flow_dataset.iloc[:, :-1].astype('float64').values
        y_flow = flow_dataset.iloc[:, -1].values

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X_flow, y_flow, test_size=0.25, random_state=0)

        # Train RandomForest
        classifier = RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0)
        self.flow_model = classifier.fit(X_train, y_train)

        # Evaluate
        y_pred = self.flow_model.predict(X_test)
        self.logger.info("------------------------------------------------------------------------------")
        self.logger.info("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        self.logger.info(cm)

    # =============================
    # Model prediction & mitigation
    # =============================

    def flow_predict(self):
        """
        Predict whether current flows are legitimate or part of a DoS attack.
        If attack is detected, trigger mitigation.
        """
        try:
            predict_flow_dataset = pd.read_csv('PredictFlowStatsfile.csv')

            # Clean IP-like fields
            predict_flow_dataset.iloc[:, 2] = predict_flow_dataset.iloc[:, 2].str.replace('.', '')
            predict_flow_dataset.iloc[:, 3] = predict_flow_dataset.iloc[:, 3].str.replace('.', '')
            predict_flow_dataset.iloc[:, 5] = predict_flow_dataset.iloc[:, 5].str.replace('.', '')

            # Feature conversion
            X_predict = predict_flow_dataset.values.astype('float64')

            # Prediction
            y_pred = self.flow_model.predict(X_predict)

            legitimate_trafic = 0
            ddos_trafic = 0

            for i in y_pred:
                if i == 0:
                    legitimate_trafic += 1
                else:
                    ddos_trafic += 1
                    victim = int(predict_flow_dataset.iloc[i, 5]) % 20  # Victim host index

            self.logger.info("------------------------------------------------------------------------------")
            if (legitimate_trafic / len(y_pred) * 100) > 80:
                self.logger.info("Traffic is Legitimate!")
            else:
                self.logger.info("NOTICE!! DoS Attack in Progress!!!")
                self.logger.info(f"Victim Host: h{victim}")
                print("Mitigation process in progress!")
                self.mitigation = 1  # Enable mitigation in parent switch class

            self.logger.info("------------------------------------------------------------------------------")

            # Reset prediction file for next round
            with open("PredictFlowStatsfile.csv", "w") as file0:
                file0.write(
                    'timestamp,datapath_id,flow_id,ip_src,tp_src,ip_dst,tp_dst,ip_proto,icmp_code,icmp_type,'
                    'flow_duration_sec,flow_duration_nsec,idle_timeout,hard_timeout,flags,packet_count,byte_count,'
                    'packet_count_per_second,packet_count_per_nsecond,byte_count_per_second,byte_count_per_nsecond\n'
                )

        except Exception as e:
            self.logger.error(f"Prediction error: {e}")
