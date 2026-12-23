// A minimal MQTT 3.1.1 publisher over a plain TCP socket.
//
// MQTT is the messaging protocol many factories use to move machine events to
// dashboards, historians and PLC gateways. Only two packets are needed to
// publish: CONNECT (say hello to the broker) and PUBLISH (send a message on a
// topic). QoS 0 is used: fire and forget, no acknowledgement.
//
// This is written out by hand so the protocol is visible. For production,
// use a maintained client library such as Eclipse Paho or libmosquitto.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

// Building blocks, exposed so they can be unit tested.
std::vector<uint8_t> mqtt_remaining_length(size_t length);
std::vector<uint8_t> mqtt_connect_packet(const std::string& client_id);
std::vector<uint8_t> mqtt_publish_packet(const std::string& topic, const std::string& payload);

class MqttPublisher {
public:
    // Connects to host:port and sends CONNECT. Throws std::runtime_error on failure.
    MqttPublisher(const std::string& host, int port, const std::string& client_id);
    ~MqttPublisher();
    void publish(const std::string& topic, const std::string& payload);

private:
    void send_all(const std::vector<uint8_t>& bytes);
    int socket_ = -1;
};
