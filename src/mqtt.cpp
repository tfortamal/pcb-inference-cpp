#include "mqtt.h"

#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

#include <stdexcept>

namespace {
// MQTT strings are a 2-byte big-endian length followed by the bytes.
void append_string(std::vector<uint8_t>& out, const std::string& s) {
    out.push_back(uint8_t(s.size() >> 8));
    out.push_back(uint8_t(s.size() & 0xFF));
    out.insert(out.end(), s.begin(), s.end());
}
}  // namespace

// The packet length uses 7 bits per byte; the top bit says "another byte follows".
std::vector<uint8_t> mqtt_remaining_length(size_t length) {
    std::vector<uint8_t> out;
    do {
        uint8_t byte = length % 128;
        length /= 128;
        if (length > 0) byte |= 0x80;
        out.push_back(byte);
    } while (length > 0);
    return out;
}

std::vector<uint8_t> mqtt_connect_packet(const std::string& client_id) {
    std::vector<uint8_t> body;
    append_string(body, "MQTT");     // protocol name
    body.push_back(4);               // protocol level 4 = MQTT 3.1.1
    body.push_back(0x02);            // flags: clean session
    body.push_back(0);               // keep-alive (seconds), high byte
    body.push_back(60);              // keep-alive, low byte
    append_string(body, client_id);

    std::vector<uint8_t> packet = {0x10};   // packet type 1 = CONNECT
    auto length = mqtt_remaining_length(body.size());
    packet.insert(packet.end(), length.begin(), length.end());
    packet.insert(packet.end(), body.begin(), body.end());
    return packet;
}

std::vector<uint8_t> mqtt_publish_packet(const std::string& topic, const std::string& payload) {
    std::vector<uint8_t> body;
    append_string(body, topic);
    body.insert(body.end(), payload.begin(), payload.end());   // QoS 0: no packet id

    std::vector<uint8_t> packet = {0x30};   // packet type 3 = PUBLISH, QoS 0
    auto length = mqtt_remaining_length(body.size());
    packet.insert(packet.end(), length.begin(), length.end());
    packet.insert(packet.end(), body.begin(), body.end());
    return packet;
}

MqttPublisher::MqttPublisher(const std::string& host, int port, const std::string& client_id) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* result = nullptr;
    if (getaddrinfo(host.c_str(), std::to_string(port).c_str(), &hints, &result) != 0) {
        throw std::runtime_error("MQTT: cannot resolve " + host);
    }
    for (addrinfo* a = result; a; a = a->ai_next) {
        socket_ = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (socket_ >= 0 && ::connect(socket_, a->ai_addr, a->ai_addrlen) == 0) break;
        if (socket_ >= 0) ::close(socket_);
        socket_ = -1;
    }
    freeaddrinfo(result);
    if (socket_ < 0) throw std::runtime_error("MQTT: cannot connect to " + host + ":" + std::to_string(port));

    send_all(mqtt_connect_packet(client_id));
    uint8_t connack[4];   // broker replies CONNACK: 0x20 0x02 flags return-code
    if (::recv(socket_, connack, 4, MSG_WAITALL) != 4 || connack[0] != 0x20 || connack[3] != 0) {
        throw std::runtime_error("MQTT: broker refused the connection");
    }
}

MqttPublisher::~MqttPublisher() {
    if (socket_ >= 0) {
        uint8_t disconnect[2] = {0xE0, 0x00};   // packet type 14 = DISCONNECT
        ::send(socket_, disconnect, 2, 0);
        ::close(socket_);
    }
}

void MqttPublisher::publish(const std::string& topic, const std::string& payload) {
    send_all(mqtt_publish_packet(topic, payload));
}

void MqttPublisher::send_all(const std::vector<uint8_t>& bytes) {
    size_t sent = 0;
    while (sent < bytes.size()) {
        ssize_t n = ::send(socket_, bytes.data() + sent, bytes.size() - sent, 0);
        if (n <= 0) throw std::runtime_error("MQTT: send failed");
        sent += size_t(n);
    }
}
