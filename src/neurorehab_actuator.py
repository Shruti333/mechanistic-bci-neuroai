class NeurorehabActuatorInterface:
    """Translates AI controller states into clinical FES parameters."""
    def __init__(self):
        self.fes_pulse_width_us = 0
        self.fes_amplitude_mA = 0.0
        self.robotic_assist_torque = 0.0
        
    def compute_rehab_action(self, decision_state):
        confidence = decision_state["intent_confidence"]
        ai_risk = decision_state["ai_fatigue_risk"]
        class_label = decision_state["predicted_class"]
        
        rehab_status = "STANDBY"
        if confidence >= 0.75 and ai_risk < 0.50 and class_label != 0:
            self.fes_amplitude_mA = round(10.0 + (confidence * 10.0), 1)
            self.fes_pulse_width_us = 250
            self.robotic_assist_torque = round(5.0 * confidence, 2)
            rehab_status = f"ACTIVE_THERAPY_ASSIST (Class {class_label})"
        elif ai_risk >= 0.70 or class_label == 0:
            self.fes_amplitude_mA = 0.0
            self.fes_pulse_width_us = 0
            self.robotic_assist_torque = 0.0
            rehab_status = "REST_PERIOD_ENFORCED"
        else:
            self.fes_amplitude_mA = 5.0
            self.fes_pulse_width_us = 150
            self.robotic_assist_torque = 1.0
            rehab_status = "NEURAL_PRIMING_MODE"
            
        return {
            "actuator_status": rehab_status,
            "FES_amplitude_mA": self.fes_amplitude_mA,
            "FES_pulse_width_us": self.fes_pulse_width_us,
            "robotic_assist_torque_Nm": self.robotic_assist_torque
        }
