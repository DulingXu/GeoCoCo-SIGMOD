/*
 * GeoGauss C++17 Integration Adapter for GeoCoCo (§5, p.14-15)
 *
 * Demonstrates replacing GeoGauss's point-to-point ZeroMQ synchronization loop
 * (`zmq_send` / `zmq_recv` across all N-1 peers) with a single intent-driven
 * `geococo::GeoGaussAdapter::AllToAll(epoch_id, local_delta_buf)` call.
 */

#pragma once

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace geococo {

inline std::string Base64Encode(const std::string& in) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0, valb = -6;
    for (unsigned char c : in) {
        val = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            out.push_back(kTable[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) out.push_back(kTable[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

class GeoGaussAdapter {
public:
    GeoGaussAdapter(int32_t node_id, const std::string& bridge_host = "127.0.0.1",
                    uint16_t bridge_port = 19900)
        : node_id_(node_id), host_(bridge_host), port_(bridge_port), sock_fd_(-1) {}

    ~GeoGaussAdapter() { Disconnect(); }

    void Connect() {
        sock_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sock_fd_ < 0) {
            throw std::runtime_error("Failed to create GeoCoCo IPC socket");
        }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port_);
        ::inet_pton(AF_INET, host_.c_str(), &addr.sin_addr);
        if (::connect(sock_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            ::close(sock_fd_);
            sock_fd_ = -1;
            throw std::runtime_error("Failed to connect to GeoCoCo bridge daemon");
        }
    }

    void Disconnect() {
        if (sock_fd_ >= 0) {
            ::close(sock_fd_);
            sock_fd_ = -1;
        }
    }

    /*
     * Drop-in replacement for GeoGauss's epoch synchronization loop:
     *
     * Before (Default GeoGauss with ZeroMQ):
     *   for (int peer : peers) zmq_send(pub_sock[peer], epoch_buf, len, 0);
     *   for (int peer : peers) zmq_recv(sub_sock[peer], rx_buf[peer], cap, 0);
     *
     * After (With GeoCoCo):
     *   std::string merged_json = adapter.AllToAll(epoch_id, serialized_epoch_deltas);
     */
    std::string AllToAll(uint64_t epoch_id, const std::string& local_epoch_deltas) {
        if (sock_fd_ < 0) Connect();
        std::ostringstream req;
        req << "{\"cmd\":\"ALL_TO_ALL\",\"epoch_id\":" << epoch_id
            << ",\"node_id\":" << node_id_
            << ",\"payload_b64\":\"" << Base64Encode(local_epoch_deltas) << "\"}";
        SendFrame(req.str());
        return RecvFrame();
    }

    void ReportPeerRtt(int32_t peer_id, double rtt_ms, uint64_t round_idx) {
        if (sock_fd_ < 0) Connect();
        std::ostringstream req;
        req << "{\"cmd\":\"REPORT_RTT\",\"src\":" << node_id_
            << ",\"dst\":" << peer_id
            << ",\"rtt_ms\":" << rtt_ms
            << ",\"round_idx\":" << round_idx << "}";
        SendFrame(req.str());
        (void)RecvFrame();
    }

private:
    void SendFrame(const std::string& json_str) {
        uint32_t net_len = htonl(static_cast<uint32_t>(json_str.size()));
        WriteAll(&net_len, sizeof(net_len));
        WriteAll(json_str.data(), json_str.size());
    }

    std::string RecvFrame() {
        uint32_t net_len = 0;
        ReadAll(&net_len, sizeof(net_len));
        uint32_t len = ntohl(net_len);
        std::string buf(len, '\0');
        ReadAll(&buf[0], len);
        return buf;
    }

    void WriteAll(const void* data, size_t len) {
        const auto* ptr = static_cast<const uint8_t*>(data);
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(sock_fd_, ptr + sent, len - sent, 0);
            if (n <= 0) throw std::runtime_error("GeoCoCo IPC write error");
            sent += static_cast<size_t>(n);
        }
    }

    void ReadAll(void* data, size_t len) {
        auto* ptr = static_cast<uint8_t*>(data);
        size_t got = 0;
        while (got < len) {
            ssize_t n = ::recv(sock_fd_, ptr + got, len - got, 0);
            if (n <= 0) throw std::runtime_error("GeoCoCo IPC read error");
            got += static_cast<size_t>(n);
        }
    }

    int32_t node_id_;
    std::string host_;
    uint16_t port_;
    int sock_fd_;
};

}  // namespace geococo
